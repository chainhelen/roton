use roton_core::quant::{GgmlType, dequantize_row_to_f32};

#[test]
fn q5_rows_match_llama_cpp_reference() {
    for (dtype, packed, expected) in [
        (
            GgmlType::Q5_0,
            include_bytes!("fixtures/q5_0.bin").as_slice(),
            include_bytes!("fixtures/q5_0.f32le").as_slice(),
        ),
        (
            GgmlType::Q5_1,
            include_bytes!("fixtures/q5_1.bin").as_slice(),
            include_bytes!("fixtures/q5_1.f32le").as_slice(),
        ),
        (
            GgmlType::Q5K,
            include_bytes!("fixtures/q5_k.bin").as_slice(),
            include_bytes!("fixtures/q5_k.f32le").as_slice(),
        ),
    ] {
        let expected: Vec<f32> = expected
            .as_chunks::<4>()
            .0
            .iter()
            .map(|bytes| f32::from_le_bytes(*bytes))
            .collect();
        let mut actual = vec![f32::NAN; expected.len()];
        dequantize_row_to_f32(dtype, packed, &mut actual).unwrap();
        assert_eq!(
            actual, expected,
            "{dtype} differs from llama.cpp dequantization"
        );
        assert!(dequantize_row_to_f32(dtype, &packed[..packed.len() - 1], &mut actual).is_err());
        assert!(dequantize_row_to_f32(dtype, packed, &mut actual[..expected.len() - 1]).is_err());
    }
}

#[test]
fn incomplete_rows_are_rejected_without_partial_writes() {
    for dtype in [
        GgmlType::F32,
        GgmlType::F16,
        GgmlType::Q8_0,
        GgmlType::Q4_0,
        GgmlType::Q4K,
        GgmlType::Q5_0,
        GgmlType::Q5K,
        GgmlType::Q5_1,
        GgmlType::Q6K,
    ] {
        let (n, size) = dtype.block_layout().unwrap();
        let mut dst = vec![123.0; n as usize];
        assert!(dequantize_row_to_f32(dtype, &vec![0; size as usize - 1], &mut dst).is_err());
        assert!(dst.iter().all(|&v| v == 123.0));
    }
}
