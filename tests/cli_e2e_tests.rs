use std::fs;
use std::path::PathBuf;
use std::process::Command;

#[test]
fn test_cli_end_to_end_generate_profile_and_inspect_safetensors() {
    let bin = env!("CARGO_BIN_EXE_tiny-llm-engine");
    let pid = std::process::id();
    let dir = PathBuf::from(format!("/tmp/tiny-llm-cli-e2e-{}", pid));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    // 1. Write a valid SafeTensors file and inspect via CLI
    let header = br#"{"emb":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]}}"#;
    let mut st_bytes = Vec::new();
    st_bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
    st_bytes.extend_from_slice(header);
    for v in [0.1f32, 0.2, 0.3, 0.4] {
        st_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let st_path = dir.join("tiny.safetensors");
    fs::write(&st_path, &st_bytes).unwrap();

    let out_st = Command::new(bin)
        .args(["--inspect-safetensors", st_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(out_st.status.success());
    let stdout_st = String::from_utf8_lossy(&out_st.stdout);
    assert!(stdout_st.contains("emb F32 shape=[2, 2]"));

    // 2. Write synthetic checkpoint + tokenizer and run full CLI generation + profiler
    let (dim, hdim, nl, nh, nkv, vs, sl) = (4usize, 8, 1, 2, 2, 6, 8);
    let mut model_bytes = Vec::new();
    for v in [dim, hdim, nl, nh, nkv, vs, sl] {
        model_bytes.extend_from_slice(&(v as i32).to_le_bytes());
    }
    let kv_dim = (dim * nkv) / nh;
    let total_floats = vs * dim + nl * dim + nl * dim * dim + nl * dim * kv_dim * 2
        + nl * dim * dim + nl * dim + nl * dim * hdim * 2 + nl * hdim * dim + dim;
    for i in 0..total_floats {
        model_bytes.extend_from_slice(&((((i % 7) as f32) - 3.0) * 0.05).to_le_bytes());
    }
    let model_path = dir.join("m.bin");
    fs::write(&model_path, &model_bytes).unwrap();

    let mut tok_bytes = Vec::new();
    tok_bytes.extend_from_slice(&4i32.to_le_bytes());
    for s in ["", "<s>", "</s>", " ", "a", "b"] {
        tok_bytes.extend_from_slice(&0.0f32.to_le_bytes());
        tok_bytes.extend_from_slice(&(s.len() as i32).to_le_bytes());
        tok_bytes.extend_from_slice(s.as_bytes());
    }
    let tok_path = dir.join("tok.bin");
    fs::write(&tok_path, &tok_bytes).unwrap();

    let out_gen = Command::new(bin)
        .args([
            "--model", model_path.to_str().unwrap(),
            "--tokenizer", tok_path.to_str().unwrap(),
            "--prompt", "ab",
            "--steps", "5",
            "--temp", "0.8",
            "--top-p", "0.9",
            "--seed", "99",
            "--profile",
        ])
        .output()
        .unwrap();
    assert!(out_gen.status.success(), "stderr: {}", String::from_utf8_lossy(&out_gen.stderr));
    let stderr_gen = String::from_utf8_lossy(&out_gen.stderr);
    assert!(stderr_gen.contains("Profiler Report"));
    assert!(stderr_gen.contains("lm_head"));

    let _ = fs::remove_dir_all(&dir);
}
