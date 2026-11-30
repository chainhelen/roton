use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::time::{SystemTime, UNIX_EPOCH};

use roton_core::sampler::SamplerConfig;
use roton_metal::MetalContext;
use roton_metal::gguf_runner::{CachedDecodeSession, GenerateOptions, GgufRunner, PrefillOptions};

use crate::json::{self, Json, escape_json_str};

#[derive(Debug, Clone)]
pub struct ServeConfig {
    pub host: String,
    pub port: u16,
    pub model_id: String,
    pub max_ctx: usize,
    pub default_max_tokens: usize,
    pub prefill: PrefillOptions,
}

#[derive(Debug, Clone)]
struct ParsedChatRequest {
    system: Option<String>,
    history: Vec<(String, String)>,
    user_msg: String,
    max_tokens: usize,
    sampler: SamplerConfig,
    stream: bool,
    requested_model: Option<String>,
}

fn unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn extract_content_text(val: &Json) -> String {
    if let Some(s) = val.as_str() {
        return s.to_string();
    }
    if let Some(arr) = val.as_array() {
        let mut out = String::new();
        for item in arr {
            if let Some(t) = item.get("text").and_then(Json::as_str) {
                if !out.is_empty() {
                    out.push('\n');
                }
                out.push_str(t);
            }
        }
        return out;
    }
    String::new()
}

fn parse_chat_body(
    body: &str,
    default_max_tokens: usize,
    is_anthropic: bool,
) -> Result<ParsedChatRequest, String> {
    let root = json::parse(body)?;
    let requested_model = root.get("model").and_then(Json::as_str).map(String::from);
    let max_tokens = root
        .get("max_tokens")
        .or_else(|| root.get("max_completion_tokens"))
        .and_then(Json::as_u64)
        .map(|n| (n as usize).max(1))
        .unwrap_or(default_max_tokens);
    let temperature = root
        .get("temperature")
        .and_then(Json::as_f64)
        .map(|v| (v as f32).max(0.0))
        .unwrap_or(0.0);
    let top_p = root
        .get("top_p")
        .and_then(Json::as_f64)
        .map(|v| (v as f32).clamp(1e-4, 1.0))
        .unwrap_or(1.0);
    let seed = root.get("seed").and_then(Json::as_u64).unwrap_or(42);
    let stream = root.get("stream").and_then(Json::as_bool).unwrap_or(false);

    let mut system = if is_anthropic {
        root.get("system")
            .map(extract_content_text)
            .filter(|s| !s.is_empty())
    } else {
        None
    };

    let msgs = root
        .get("messages")
        .and_then(Json::as_array)
        .ok_or_else(|| "request JSON missing 'messages' array".to_string())?;

    let mut turns: Vec<(String, String)> = Vec::new();
    for m in msgs {
        let role = m.get("role").and_then(Json::as_str).unwrap_or("user");
        let content = m
            .get("content")
            .map(extract_content_text)
            .unwrap_or_default();
        if role == "system" {
            match &mut system {
                Some(existing) => {
                    existing.push('\n');
                    existing.push_str(&content);
                }
                None => system = Some(content),
            }
        } else {
            turns.push((role.to_string(), content));
        }
    }

    let mut history: Vec<(String, String)> = Vec::new();
    let mut pending_user: Option<String> = None;
    for (role, content) in turns {
        if role == "assistant" {
            let u = pending_user.take().unwrap_or_default();
            history.push((u, content));
        } else {
            match &mut pending_user {
                Some(prev) => {
                    prev.push('\n');
                    prev.push_str(&content);
                }
                None => pending_user = Some(content),
            }
        }
    }
    let user_msg = pending_user.unwrap_or_default();

    Ok(ParsedChatRequest {
        system,
        history,
        user_msg,
        max_tokens,
        sampler: SamplerConfig {
            temperature,
            top_p,
            seed,
        },
        stream,
        requested_model,
    })
}

struct HttpRequest {
    method: String,
    path: String,
    body: String,
}

fn read_http_request(stream: &mut TcpStream) -> Result<Option<HttpRequest>, String> {
    let mut reader = BufReader::new(stream.try_clone().map_err(|e| e.to_string())?);
    let mut req_line = String::new();
    let n = reader.read_line(&mut req_line).map_err(|e| e.to_string())?;
    if n == 0 {
        return Ok(None);
    }
    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let raw_target = parts.next().unwrap_or("/");
    let path = raw_target
        .split('?')
        .next()
        .unwrap_or(raw_target)
        .to_string();

    let mut content_len: usize = 0;
    loop {
        let mut line = String::new();
        let read = reader.read_line(&mut line).map_err(|e| e.to_string())?;
        if read == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':')
            && k.trim().eq_ignore_ascii_case("content-length")
            && let Ok(len) = v.trim().parse::<usize>()
        {
            content_len = len;
        }
    }

    const MAX_BODY: usize = 8 * 1024 * 1024;
    if content_len > MAX_BODY {
        return Err("HTTP body exceeds 8 MiB limit".to_string());
    }
    let mut body_bytes = vec![0u8; content_len];
    if content_len > 0 {
        reader
            .read_exact(&mut body_bytes)
            .map_err(|e| e.to_string())?;
    }
    let body = String::from_utf8_lossy(&body_bytes).into_owned();
    Ok(Some(HttpRequest { method, path, body }))
}

fn write_json_response(
    stream: &mut TcpStream,
    status: &str,
    json_body: &str,
) -> Result<(), String> {
    let resp = format!(
        "HTTP/1.1 {status}\r\n\
         Content-Type: application/json\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Headers: Content-Type, Authorization, x-api-key, anthropic-version\r\n\
         Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n\
         {json_body}",
        json_body.len()
    );
    stream.write_all(resp.as_bytes()).map_err(|e| e.to_string())
}

fn write_sse_headers(stream: &mut TcpStream) -> Result<(), String> {
    let hdr = "HTTP/1.1 200 OK\r\n\
               Content-Type: text/event-stream\r\n\
               Cache-Control: no-cache\r\n\
               Access-Control-Allow-Origin: *\r\n\
               Access-Control-Allow-Headers: Content-Type, Authorization, x-api-key, anthropic-version\r\n\
               Connection: close\r\n\r\n";
    stream
        .write_all(hdr.as_bytes())
        .map_err(|e| e.to_string())?;
    stream.flush().map_err(|e| e.to_string())
}

fn handle_openai_chat(
    stream: &mut TcpStream,
    ctx: &MetalContext,
    runner: &GgufRunner,
    session: &mut CachedDecodeSession,
    cfg: &ServeConfig,
    req_body: &str,
    req_num: u64,
) -> Result<(), String> {
    let parsed = match parse_chat_body(req_body, cfg.default_max_tokens, false) {
        Ok(p) => p,
        Err(e) => {
            let err_json = format!(
                r#"{{"error":{{"message":{},"type":"invalid_request_error"}}}}"#,
                escape_json_str(&e)
            );
            return write_json_response(stream, "400 Bad Request", &err_json);
        }
    };

    let model_name = parsed.requested_model.as_deref().unwrap_or(&cfg.model_id);
    let prompt = runner.tokenizer.format_chat_prompt(
        parsed.system.as_deref(),
        &parsed.history,
        &parsed.user_msg,
    );
    let created = unix_secs();
    let id = format!("chatcmpl-roton-{req_num}");

    if parsed.stream {
        write_sse_headers(stream)?;
        let res = runner.generate_with_session(
            ctx,
            session,
            &prompt,
            parsed.max_tokens,
            GenerateOptions {
                prefill: cfg.prefill,
                sampler: parsed.sampler,
            },
            |piece| {
                let chunk = format!(
                    "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{\"content\":{}}},\"finish_reason\":null}}]}}\n\n",
                    escape_json_str(&id),
                    escape_json_str(model_name),
                    escape_json_str(piece),
                );
                let _ = stream.write_all(chunk.as_bytes());
                let _ = stream.flush();
            },
        );
        match res {
            Ok((_ids, stats)) => {
                let done = format!(
                    "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"stop\"}}]}}\n\ndata: [DONE]\n\n",
                    escape_json_str(&id),
                    escape_json_str(model_name),
                );
                let _ = stream.write_all(done.as_bytes());
                let _ = stream.flush();
                eprintln!(
                    "[serve] POST /v1/chat/completions (stream) | prefill {} tok (cached {}, {:.1} tok/s) | decode {} steps ({:.1} steps/s)",
                    stats.prompt_tokens,
                    stats.cached_prompt_tokens,
                    stats.prefill_tok_s(),
                    stats.decode_steps,
                    stats.decode_tok_s()
                );
            }
            Err(e) => {
                let err_ev = format!("data: {{\"error\":{}}}\n\n", escape_json_str(&e));
                let _ = stream.write_all(err_ev.as_bytes());
            }
        }
        return Ok(());
    }

    let mut content = String::new();
    match runner.generate_with_session(
        ctx,
        session,
        &prompt,
        parsed.max_tokens,
        GenerateOptions {
            prefill: cfg.prefill,
            sampler: parsed.sampler,
        },
        |piece| content.push_str(piece),
    ) {
        Ok((_ids, stats)) => {
            eprintln!(
                "[serve] POST /v1/chat/completions | prefill {} tok (cached {}, {:.1} tok/s) | decode {} steps ({:.1} steps/s)",
                stats.prompt_tokens,
                stats.cached_prompt_tokens,
                stats.prefill_tok_s(),
                stats.decode_steps,
                stats.decode_tok_s()
            );
            let total_tokens = stats.prompt_tokens + stats.generated_tokens;
            let body = format!(
                "{{\"id\":{},\"object\":\"chat.completion\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":{}}},\"finish_reason\":\"stop\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{total_tokens}}}}}",
                escape_json_str(&id),
                escape_json_str(model_name),
                escape_json_str(&content),
                stats.prompt_tokens,
                stats.generated_tokens,
            );
            write_json_response(stream, "200 OK", &body)
        }
        Err(e) => {
            let err_json = format!(
                r#"{{"error":{{"message":{},"type":"server_error"}}}}"#,
                escape_json_str(&e)
            );
            write_json_response(stream, "500 Internal Server Error", &err_json)
        }
    }
}

fn handle_anthropic_messages(
    stream: &mut TcpStream,
    ctx: &MetalContext,
    runner: &GgufRunner,
    session: &mut CachedDecodeSession,
    cfg: &ServeConfig,
    req_body: &str,
    req_num: u64,
) -> Result<(), String> {
    let parsed = match parse_chat_body(req_body, cfg.default_max_tokens, true) {
        Ok(p) => p,
        Err(e) => {
            let err_json = format!(
                r#"{{"type":"error","error":{{"type":"invalid_request_error","message":{}}}}}"#,
                escape_json_str(&e)
            );
            return write_json_response(stream, "400 Bad Request", &err_json);
        }
    };

    let model_name = parsed.requested_model.as_deref().unwrap_or(&cfg.model_id);
    let prompt = runner.tokenizer.format_chat_prompt(
        parsed.system.as_deref(),
        &parsed.history,
        &parsed.user_msg,
    );
    let id = format!("msg_roton_{req_num}");

    if parsed.stream {
        write_sse_headers(stream)?;
        let start = format!(
            "event: message_start\ndata: {{\"type\":\"message_start\",\"message\":{{\"id\":{},\"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"model\":{},\"stop_reason\":null,\"usage\":{{\"input_tokens\":0,\"output_tokens\":0}}}}}}\n\n\
             event: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{{\"type\":\"text\",\"text\":\"\"}}}}\n\n",
            escape_json_str(&id),
            escape_json_str(model_name),
        );
        stream
            .write_all(start.as_bytes())
            .map_err(|e| e.to_string())?;
        stream.flush().map_err(|e| e.to_string())?;

        let res = runner.generate_with_session(
            ctx,
            session,
            &prompt,
            parsed.max_tokens,
            GenerateOptions {
                prefill: cfg.prefill,
                sampler: parsed.sampler,
            },
            |piece| {
                let ev = format!(
                    "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{{\"type\":\"text_delta\",\"text\":{}}}}}\n\n",
                    escape_json_str(piece),
                );
                let _ = stream.write_all(ev.as_bytes());
                let _ = stream.flush();
            },
        );
        match res {
            Ok((_ids, stats)) => {
                let end = format!(
                    "event: content_block_stop\ndata: {{\"type\":\"content_block_stop\",\"index\":0}}\n\n\
                     event: message_delta\ndata: {{\"type\":\"message_delta\",\"delta\":{{\"stop_reason\":\"end_turn\",\"stop_sequence\":null}},\"usage\":{{\"output_tokens\":{}}}}}\n\n\
                     event: message_stop\ndata: {{\"type\":\"message_stop\"}}\n\n",
                    stats.generated_tokens,
                );
                let _ = stream.write_all(end.as_bytes());
                let _ = stream.flush();
                eprintln!(
                    "[serve] POST /v1/messages (stream) | prefill {} tok (cached {}, {:.1} tok/s) | decode {} steps ({:.1} steps/s)",
                    stats.prompt_tokens,
                    stats.cached_prompt_tokens,
                    stats.prefill_tok_s(),
                    stats.decode_steps,
                    stats.decode_tok_s()
                );
            }
            Err(e) => {
                let err_ev = format!(
                    "event: error\ndata: {{\"type\":\"error\",\"error\":{{\"type\":\"api_error\",\"message\":{}}}}}\n\n",
                    escape_json_str(&e)
                );
                let _ = stream.write_all(err_ev.as_bytes());
            }
        }
        return Ok(());
    }

    let mut content = String::new();
    match runner.generate_with_session(
        ctx,
        session,
        &prompt,
        parsed.max_tokens,
        GenerateOptions {
            prefill: cfg.prefill,
            sampler: parsed.sampler,
        },
        |piece| content.push_str(piece),
    ) {
        Ok((_ids, stats)) => {
            eprintln!(
                "[serve] POST /v1/messages | prefill {} tok (cached {}, {:.1} tok/s) | decode {} steps ({:.1} steps/s)",
                stats.prompt_tokens,
                stats.cached_prompt_tokens,
                stats.prefill_tok_s(),
                stats.decode_steps,
                stats.decode_tok_s()
            );
            let body = format!(
                "{{\"id\":{},\"type\":\"message\",\"role\":\"assistant\",\"model\":{},\"content\":[{{\"type\":\"text\",\"text\":{}}}],\"stop_reason\":\"end_turn\",\"stop_sequence\":null,\"usage\":{{\"input_tokens\":{},\"output_tokens\":{}}}}}",
                escape_json_str(&id),
                escape_json_str(model_name),
                escape_json_str(&content),
                stats.prompt_tokens,
                stats.generated_tokens,
            );
            write_json_response(stream, "200 OK", &body)
        }
        Err(e) => {
            let err_json = format!(
                r#"{{"type":"error","error":{{"type":"api_error","message":{}}}}}"#,
                escape_json_str(&e)
            );
            write_json_response(stream, "500 Internal Server Error", &err_json)
        }
    }
}

pub fn run_server(model_path: &str, cfg: ServeConfig) -> Result<(), String> {
    let ctx = MetalContext::new()?;
    let runner = GgufRunner::load(&ctx, model_path, cfg.max_ctx)?;
    let mut session = CachedDecodeSession::new(&ctx, &runner)?;

    let addr = format!("{}:{}", cfg.host, cfg.port);
    let listener = TcpListener::bind(&addr).map_err(|e| format!("failed to bind {addr}: {e}"))?;

    eprintln!(
        "roton {} server listening on http://{addr}",
        env!("CARGO_PKG_VERSION")
    );
    eprintln!(
        "  Model      : {} ({}L × d={}, heads={}/{}, hd={})",
        cfg.model_id,
        runner.cfg.num_layers,
        runner.cfg.hidden_size,
        runner.cfg.num_heads,
        runner.cfg.num_kv_heads,
        runner.cfg.head_dim()
    );
    eprintln!(
        "  Endpoints  : GET /health, GET /v1/models, POST /v1/chat/completions, POST /v1/messages"
    );
    eprintln!(
        "  Claude Code: ANTHROPIC_BASE_URL=http://{addr} ANTHROPIC_API_KEY=roton claude --model {}",
        cfg.model_id
    );

    let mut req_num = 0u64;
    for incoming in listener.incoming() {
        let mut stream = match incoming {
            Ok(s) => s,
            Err(e) => {
                eprintln!("[serve] accept error: {e}");
                continue;
            }
        };
        let req = match read_http_request(&mut stream) {
            Ok(Some(r)) => r,
            Ok(None) => continue,
            Err(e) => {
                let _ = write_json_response(
                    &mut stream,
                    "400 Bad Request",
                    &format!(r#"{{"error":{}}}"#, escape_json_str(&e)),
                );
                continue;
            }
        };
        req_num += 1;

        let res = match (req.method.as_str(), req.path.as_str()) {
            ("OPTIONS", _) => write_json_response(&mut stream, "204 No Content", ""),
            ("GET", "/health") => {
                let body = format!(
                    r#"{{"status":"ok","version":{},"model":{}}}"#,
                    escape_json_str(env!("CARGO_PKG_VERSION")),
                    escape_json_str(&cfg.model_id)
                );
                write_json_response(&mut stream, "200 OK", &body)
            }
            ("GET", "/v1/models") => {
                let body = format!(
                    r#"{{"object":"list","data":[{{"id":{},"object":"model","created":{},"owned_by":"roton"}}]}}"#,
                    escape_json_str(&cfg.model_id),
                    unix_secs()
                );
                write_json_response(&mut stream, "200 OK", &body)
            }
            ("POST", "/v1/chat/completions") => handle_openai_chat(
                &mut stream,
                &ctx,
                &runner,
                &mut session,
                &cfg,
                &req.body,
                req_num,
            ),
            ("POST", "/v1/messages") => handle_anthropic_messages(
                &mut stream,
                &ctx,
                &runner,
                &mut session,
                &cfg,
                &req.body,
                req_num,
            ),
            _ => write_json_response(&mut stream, "404 Not Found", r#"{"error":"not found"}"#),
        };
        if let Err(e) = res {
            eprintln!("[serve] response error: {e}");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_openai_and_anthropic_content_blocks() {
        let oa = r#"{"model":"qwen3","max_tokens":64,"temperature":0.6,"stream":true,"messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"Hi"},{"role":"assistant","content":"Hello!"},{"role":"user","content":"2+2?"}]}"#;
        let p = parse_chat_body(oa, 256, false).expect("openai parse");
        assert_eq!(p.system.as_deref(), Some("Be brief."));
        assert_eq!(p.history.len(), 1);
        assert_eq!(p.user_msg, "2+2?");
        assert_eq!(p.max_tokens, 64);
        assert!(p.stream);

        let ant = r#"{"model":"qwen3","max_tokens":128,"system":[{"type":"text","text":"Code concisely."}],"messages":[{"role":"user","content":[{"type":"text","text":"Explain Metal 4."}]}]}"#;
        let p2 = parse_chat_body(ant, 256, true).expect("anthropic parse");
        assert_eq!(p2.system.as_deref(), Some("Code concisely."));
        assert_eq!(p2.user_msg, "Explain Metal 4.");
        assert_eq!(p2.max_tokens, 128);
        assert!(!p2.stream);
    }
}
