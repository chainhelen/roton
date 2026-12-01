//! Experimental sequential layer pipeline over persistent TCP connections.
mod wire;

use std::fs::File;
use std::io::{self, BufReader, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::ops::Range;
use std::path::Path;
use std::process::ExitCode;
use std::time::{Duration, Instant};

use roton_core::{gguf::GgufFile, sha256, tokenizer::Tokenizer};
use roton_metal::MetalContext;
use roton_metal::gguf_runner::{GgufRunner, GgufStage};
use wire::*;

const USAGE: &str = "Experimental TCP layer pipeline (greedy, sequential prefill):
  roton cluster worker MODEL --layers START:END [--listen 127.0.0.1:9101] [--max-ctx 512]
  roton cluster run MODEL 'PROMPT' --workers IP:PORT,IP:PORT [--max-tokens 32] [--chat] [--report FILE]
  roton cluster verify MODEL 'PROMPT' --workers IP:PORT,IP:PORT [same options as run]
START is inclusive; END is exclusive. Every process needs the identical source GGUF.
Set ROTON_CLUSTER_TOKEN (16..256 bytes) on coordinator and workers. Plaintext TCP:
use only a trusted private network. No RDMA, discovery, batching or serving integration.
verify also loads the full model locally and compares generated token IDs exactly.";

struct Options {
    mode: String,
    model: String,
    prompt: String,
    layers: Option<Range<usize>>,
    listen: SocketAddr,
    workers: Vec<SocketAddr>,
    context: usize,
    max_tokens: usize,
    chat: bool,
    report: Option<String>,
}

fn number(s: &str, max: usize) -> Result<usize, String> {
    let n = s
        .parse::<usize>()
        .map_err(|_| format!("invalid integer: {s}"))?;
    if n == 0 || n > max {
        return Err(format!("expected integer in 1..={max}"));
    }
    Ok(n)
}

fn parse(args: &[String]) -> Result<Options, String> {
    let mode = args.first().ok_or(USAGE)?.as_str();
    if !matches!(mode, "worker" | "run" | "verify") {
        return Err(USAGE.into());
    }
    let model = args.get(1).ok_or(USAGE)?.clone();
    let worker = mode == "worker";
    let mut o = Options {
        mode: mode.into(),
        model,
        prompt: String::new(),
        layers: None,
        listen: "127.0.0.1:9101".parse().unwrap(),
        workers: Vec::new(),
        context: 512,
        max_tokens: 32,
        chat: false,
        report: None,
    };
    let mut i = 2;
    if !worker {
        o.prompt = args.get(i).ok_or(USAGE)?.clone();
        i += 1;
    }
    while let Some(flag) = args.get(i) {
        i += 1;
        if flag == "--chat" && !worker {
            o.chat = true;
            continue;
        }
        let value = args
            .get(i)
            .ok_or_else(|| format!("missing value for {flag}"))?;
        i += 1;
        match flag.as_str() {
            "--layers" if worker => {
                let (a, b) = value.split_once(':').ok_or("--layers expects START:END")?;
                let start = a.parse::<usize>().map_err(|_| "invalid start layer")?;
                let end = number(b, u32::MAX as usize)?;
                if start >= end {
                    return Err("layer range must be non-empty".into());
                }
                o.layers = Some(start..end);
            }
            "--listen" if worker => {
                o.listen = value.parse().map_err(|_| "--listen expects an IP:PORT")?
            }
            "--max-ctx" if worker => o.context = number(value, 131072)?,
            "--workers" if !worker => {
                o.workers = value
                    .split(',')
                    .map(|s| {
                        s.parse().map_err(|_| {
                            "--workers expects comma-separated IP:PORT addresses".to_string()
                        })
                    })
                    .collect::<Result<_, _>>()?;
                if o.workers.is_empty() || o.workers.len() > 64 {
                    return Err("expected 1..64 workers".into());
                }
            }
            "--max-tokens" if !worker => o.max_tokens = number(value, 131072)?,
            "--report" if !worker => o.report = Some(value.clone()),
            _ => return Err(format!("unknown option for {mode}: {flag}")),
        }
    }
    if worker && o.layers.is_none() {
        return Err("worker requires --layers START:END".into());
    }
    if !worker && o.workers.is_empty() {
        return Err("run/verify requires --workers".into());
    }
    for (i, address) in o.workers.iter().enumerate() {
        if o.workers[..i].contains(address) {
            return Err("duplicate worker address".into());
        }
    }
    Ok(o)
}

fn secret() -> Result<Vec<u8>, String> {
    let token = std::env::var("ROTON_CLUSTER_TOKEN")
        .map_err(|_| "set ROTON_CLUSTER_TOKEN on every node")?
        .into_bytes();
    if !(16..=256).contains(&token.len()) {
        return Err("ROTON_CLUSTER_TOKEN must contain 16..256 bytes".into());
    }
    Ok(token)
}

fn fingerprint(path: &str) -> Result<[u8; 32], String> {
    let file = File::open(path).map_err(|e| e.to_string())?;
    sha256::digest(BufReader::with_capacity(1024 * 1024, file)).map_err(|e| e.to_string())
}

fn configure(stream: &TcpStream, timeout: u64) -> io::Result<()> {
    stream.set_nodelay(true)?;
    stream.set_read_timeout(Some(Duration::from_secs(timeout)))?;
    stream.set_write_timeout(Some(Duration::from_secs(timeout)))
}

fn serve_session(
    stream: &mut TcpStream,
    stage: &mut GgufStage,
    ctx: &MetalContext,
    info: &Info,
    token: &[u8],
) -> Result<(), String> {
    configure(stream, 5).map_err(|e| e.to_string())?;
    let auth = read_frame(stream, MAGIC.len() + 256).map_err(|e| e.to_string())?;
    if !auth.starts_with(MAGIC) || auth[MAGIC.len()..] != *token {
        return Err("authentication or protocol version mismatch".into());
    }
    write_frame(stream, &info.encode()).map_err(|e| e.to_string())?;
    configure(stream, 120).map_err(|e| e.to_string())?;
    stage.reset();
    loop {
        // EOF at a frame boundary is normal. Partial frames are errors and end this session.
        let mut first = [0u8; 1];
        use std::io::Read;
        match stream.read(&mut first) {
            Ok(0) => return Ok(()),
            Ok(_) => (),
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e.to_string()),
        }
        let limit = 6 + if stage.is_first() { 4 } else { info.hidden * 4 };
        let body =
            read_frame(&mut (&first[..]).chain(&mut *stream), limit).map_err(|e| e.to_string())?;
        if body.len() != limit || body[0] != STEP || body[1] > 1 {
            return Err("invalid step request".into());
        }
        let pos = u32::from_le_bytes(body[2..6].try_into().unwrap()) as usize;
        let compute_logits = body[1] == 1;
        let next = if stage.is_first() {
            stage.forward(
                ctx,
                Some(u32::from_le_bytes(body[6..10].try_into().unwrap())),
                None,
                pos,
                compute_logits,
            )?
        } else {
            let hidden = floats(&body[6..], info.hidden)?;
            stage.forward(ctx, None, Some(&hidden), pos, compute_logits)?
        };
        let response = if let Some(next) = next {
            let mut out = vec![TOKEN];
            out.extend(next.to_le_bytes());
            out
        } else if stage.is_last() {
            vec![ACK]
        } else {
            let mut out = Vec::with_capacity(1 + info.hidden * 4);
            out.push(HIDDEN);
            for v in stage.hidden() {
                out.extend(v.to_le_bytes());
            }
            out
        };
        write_frame(stream, &response).map_err(|e| e.to_string())?;
    }
}

fn worker(o: Options, token: &[u8]) -> Result<(), String> {
    let header = GgufFile::open(&o.model).map_err(|e| e.to_string())?;
    let total = header
        .transformer_config()
        .ok_or("missing transformer config")?
        .num_layers;
    let range = o.layers.unwrap();
    if range.end > total {
        return Err(format!(
            "range ends at {}, but model has {total} layers",
            range.end
        ));
    }
    eprintln!("Hashing checkpoint...");
    let sha = fingerprint(&o.model)?;
    let ctx = MetalContext::new()?;
    let mut stage = GgufStage::load(&ctx, Path::new(&o.model), o.context, range.clone())?;
    let cfg = stage.config();
    if cfg.hidden_size > (MAX_FRAME - 6) / 4 {
        return Err("hidden size exceeds protocol limit".into());
    }
    let info = Info {
        sha,
        total,
        start: range.start,
        end: range.end,
        hidden: cfg.hidden_size,
        vocab: cfg.vocab_size,
        context: o.context,
        weights: stage.weight_bytes() as u64,
        kv: stage.kv_bytes() as u64,
    };
    let listener = TcpListener::bind(o.listen).map_err(|e| format!("listen {}: {e}", o.listen))?;
    eprintln!(
        "READY {} layers={}:{} / {} weights={} bytes kv={} bytes sha256={}",
        listener.local_addr().map_err(|e| e.to_string())?,
        info.start,
        info.end,
        info.total,
        info.weights,
        info.kv,
        sha256::hex(&sha)
    );
    for incoming in listener.incoming() {
        let mut stream = incoming.map_err(|e| e.to_string())?;
        if let Err(err) = serve_session(&mut stream, &mut stage, &ctx, &info, token) {
            let mut message = vec![ERROR];
            message.extend(err.bytes().take(1024));
            let _ = write_frame(&mut stream, &message);
            eprintln!("Session ended: {err}");
        }
    }
    Ok(())
}

struct Peer {
    stream: TcpStream,
    info: Info,
}

fn connect(address: SocketAddr, token: &[u8]) -> Result<Peer, String> {
    let mut stream = TcpStream::connect_timeout(&address, Duration::from_secs(5))
        .map_err(|e| format!("connect {address}: {e}"))?;
    configure(&stream, 5).map_err(|e| e.to_string())?;
    let mut auth = MAGIC.to_vec();
    auth.extend(token);
    write_frame(&mut stream, &auth).map_err(|e| e.to_string())?;
    let info = Info::decode(&read_frame(&mut stream, 1025).map_err(|e| e.to_string())?)?;
    configure(&stream, 120).map_err(|e| e.to_string())?;
    Ok(Peer { stream, info })
}

fn step(
    peers: &mut [Peer],
    token: u32,
    pos: usize,
    logits: bool,
    wire_bytes: &mut u64,
) -> Result<u32, String> {
    let last = peers.len() - 1;
    let mut payload = token.to_le_bytes().to_vec();
    let mut next = 0;
    for (index, peer) in peers.iter_mut().enumerate() {
        let mut body = vec![STEP, u8::from(logits)];
        body.extend((pos as u32).to_le_bytes());
        body.extend(&payload);
        write_frame(&mut peer.stream, &body).map_err(|e| format!("worker {index} write: {e}"))?;
        let response = read_frame(&mut peer.stream, (1 + peer.info.hidden * 4).max(1025))
            .map_err(|e| format!("worker {index} read: {e}"))?;
        *wire_bytes += (8 + body.len() + response.len()) as u64;
        check_error(&response)?;
        if index < last {
            if response[0] != HIDDEN {
                return Err("expected intermediate hidden states".into());
            }
            floats(&response[1..], peer.info.hidden)?;
            payload = response[1..].to_vec();
        } else if logits {
            if response.len() != 5 || response[0] != TOKEN {
                return Err("expected greedy output token".into());
            }
            next = u32::from_le_bytes(response[1..].try_into().unwrap());
            if next as usize >= peer.info.vocab {
                return Err("worker returned out-of-range token".into());
            }
        } else if response != [ACK] {
            return Err("expected prefill acknowledgement".into());
        }
    }
    Ok(next)
}

fn run(o: Options, token: &[u8]) -> Result<(), String> {
    let header = GgufFile::open(&o.model).map_err(|e| e.to_string())?;
    let cfg = header
        .transformer_config()
        .ok_or("missing transformer config")?;
    let tokenizer = Tokenizer::from_gguf(&header)?;
    let prompt = if o.chat {
        tokenizer.format_chat_prompt(None, &[], &o.prompt)
    } else {
        o.prompt.clone()
    };
    let mut ids = tokenizer.encode(&prompt, true);
    if ids.is_empty() {
        ids.push(tokenizer.bos_id.unwrap_or(0));
    }
    let context = ids
        .len()
        .checked_add(o.max_tokens)
        .ok_or("context overflow")?;
    if context > 131072 {
        return Err("prompt + max_tokens exceeds 131072".into());
    }
    let sha = fingerprint(&o.model)?;
    let expected = Info {
        sha,
        total: cfg.num_layers,
        start: 0,
        end: cfg.num_layers,
        hidden: cfg.hidden_size,
        vocab: header
            .tensor("token_embd.weight")
            .and_then(|t| t.dims.get(1))
            .copied()
            .ok_or("missing vocabulary dimension")? as usize,
        context,
        weights: 0,
        kv: 0,
    };
    let mut peers = Vec::new();
    for address in &o.workers {
        peers.push(connect(*address, token)?);
    }
    let infos: Vec<_> = peers.iter().map(|p| p.info.clone()).collect();
    validate_chain(&infos, &expected)?;
    let mut stop = vec![tokenizer.eos_id];
    for s in ["<|im_end|>", "<|endoftext|>", "<|eot_id|>"] {
        if let Some(id) = tokenizer.token_id(s) {
            stop.push(id);
        }
    }
    let mut wire_bytes = 0;
    let prefill = Instant::now();
    let mut next = 0;
    for (pos, id) in ids.iter().enumerate() {
        next = step(&mut peers, *id, pos, pos + 1 == ids.len(), &mut wire_bytes)?;
    }
    let prefill_ms = prefill.elapsed().as_secs_f64() * 1000.0;
    let mut generated = Vec::new();
    let mut pending = Vec::new();
    let mut decode_ms = 0.0;
    let mut decode_steps = 0;
    for i in 0..o.max_tokens {
        if stop.contains(&next) {
            break;
        }
        generated.push(next);
        pending.extend(tokenizer.decode_token_bytes(next));
        if let Ok(text) = std::str::from_utf8(&pending) {
            print!("{text}");
            io::stdout().flush().map_err(|e| e.to_string())?;
            pending.clear();
        }
        if i + 1 == o.max_tokens {
            break;
        }
        let started = Instant::now();
        next = step(&mut peers, next, ids.len() + i, true, &mut wire_bytes)?;
        decode_ms += started.elapsed().as_secs_f64() * 1000.0;
        decode_steps += 1;
    }
    if !pending.is_empty() {
        print!("{}", String::from_utf8_lossy(&pending));
    }
    println!();
    drop(peers); // Release all sessions before loading the full reference model.
    let mut parity = None;
    let mut reference_tokens = Vec::new();
    if o.mode == "verify" {
        eprintln!("Checking generated token IDs against the single-process sequential runner...");
        let ctx = MetalContext::new()?;
        let runner = GgufRunner::load(&ctx, &o.model, context)?;
        reference_tokens = runner
            .generate_greedy(&ctx, &prompt, o.max_tokens, |_| {})?
            .0;
        parity = Some(reference_tokens == generated);
    }
    let worker_json: Vec<_> = infos.iter().zip(&o.workers).map(|(p,addr)| format!("{{\"address\":\"{addr}\",\"layers\":[{},{}],\"weights_bytes\":{},\"kv_bytes\":{},\"max_context\":{}}}", p.start,p.end,p.weights,p.kv,p.context)).collect();
    let report = format!(
        "{{\"protocol\":1,\"transport\":\"tcp\",\"model_sha256\":\"{}\",\"prompt_tokens\":{},\"generated_tokens\":{generated:?},\"reference_tokens\":{reference_tokens:?},\"exact_token_parity\":{},\"prefill_ms\":{prefill_ms:.3},\"decode_steps\":{decode_steps},\"decode_ms\":{decode_ms:.3},\"application_wire_bytes\":{wire_bytes},\"workers\":[{}]}}\n",
        sha256::hex(&sha),
        ids.len(),
        parity.map_or("null", |p| if p { "true" } else { "false" }),
        worker_json.join(",")
    );
    if let Some(path) = o.report {
        std::fs::write(path, &report).map_err(|e| e.to_string())?;
    }
    eprintln!(
        "Cluster: {} prompt tokens, {} output tokens, prefill {prefill_ms:.1} ms, decode {decode_ms:.1} ms / {decode_steps} steps, {wire_bytes} application bytes",
        ids.len(),
        generated.len()
    );
    if let Some(equal) = parity {
        if !equal {
            return Err(format!(
                "PARITY FAIL: cluster={generated:?}, single={reference_tokens:?}"
            ));
        }
        eprintln!(
            "PARITY PASS: all {} generated token IDs match",
            generated.len()
        );
    }
    Ok(())
}

pub fn command(args: &[String]) -> ExitCode {
    if args.is_empty() || args == ["--help"] {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    let result = (|| {
        let o = parse(args)?;
        let token = secret()?;
        if o.mode == "worker" {
            worker(o, &token)
        } else {
            run(o, &token)
        }
    })();
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reject_invalid_cli_ranges_and_modes() {
        for args in [
            vec!["worker", "model", "--layers", "2:2"],
            vec!["worker", "model", "--layers", "0:2", "--max-ctx", "0"],
            vec!["run", "model", "hi"],
            vec!["run", "model", "hi", "--layers", "0:2"],
        ] {
            assert!(parse(&args.into_iter().map(String::from).collect::<Vec<_>>()).is_err());
        }
    }
}
