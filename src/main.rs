mod cli;

use std::io::{self, Write};
use std::process;
use std::time::Instant;

use tiny_llm_engine::kv_cache::KVCache;
use tiny_llm_engine::loader::load_llama2_bin;
use tiny_llm_engine::model::{RunState, Transformer};
use tiny_llm_engine::profiler::Profiler;
use tiny_llm_engine::safetensors::SafeTensorsFile;
use tiny_llm_engine::sampler::Sampler;
use tiny_llm_engine::tokenizer::Tokenizer;

fn main() {
    let args = cli::parse_args().unwrap_or_else(|e| {
        eprintln!("Argument error: {}", e);
        process::exit(2);
    });

    if let Some(st_path) = args.inspect_safetensors {
        match SafeTensorsFile::open(&st_path) {
            Ok(st) => {
                println!("SafeTensors {} ({} tensors):", st_path.display(), st.tensors.len());
                for (name, info) in &st.tensors {
                    println!("  {} {:?} shape={:?}", name, info.dtype, info.shape);
                }
            }
            Err(e) => {
                eprintln!("SafeTensors error: {}", e);
                process::exit(1);
            }
        }
        return;
    }

    let model_path = args.model.unwrap_or_else(|| {
        eprintln!("--model is required");
        process::exit(2);
    });
    let tok_path = args.tokenizer.unwrap_or_else(|| {
        eprintln!("--tokenizer is required");
        process::exit(2);
    });

    let load_t0 = Instant::now();
    let (cfg, weights) = load_llama2_bin(&model_path).unwrap_or_else(|e| {
        eprintln!("Failed to load model: {}", e);
        process::exit(1);
    });
    let tokenizer = Tokenizer::load(&tok_path, cfg.vocab_size).unwrap_or_else(|e| {
        eprintln!("Failed to load tokenizer: {}", e);
        process::exit(1);
    });

    let transformer = Transformer::new(cfg.clone(), weights);
    if args.profile {
        eprintln!(
            "Loaded {:?} in {:.1} ms (~{:.1} MB weights)",
            cfg,
            load_t0.elapsed().as_secs_f64() * 1000.0,
            transformer.weight_bytes_per_token() as f64 / 1e6
        );
    }

    let mut state = RunState::new(&cfg);
    let mut kv_cache = KVCache::new(cfg.n_layers, cfg.seq_len, cfg.kv_dim());
    let mut sampler = Sampler::new(args.temperature, args.top_p, args.seed);
    let mut profiler = if args.profile { Some(Profiler::default()) } else { None };

    let prompt_tokens = tokenizer.encode(&args.prompt, true, false);
    if prompt_tokens.is_empty() {
        eprintln!("Prompt produced zero tokens");
        process::exit(1);
    }

    let max_steps = args.steps.min(cfg.seq_len);
    let mut token = prompt_tokens[0];
    let mut pos = 0usize;
    let gen_start = Instant::now();

    while pos < max_steps {
        transformer
            .forward(token, pos, &mut state, &mut kv_cache, profiler.as_mut())
            .unwrap_or_else(|e| {
                eprintln!("Forward error at pos {}: {}", pos, e);
                process::exit(1);
            });

        let sample_t0 = Instant::now();
        let next = if pos + 1 < prompt_tokens.len() {
            prompt_tokens[pos + 1]
        } else {
            sampler.sample(&mut state.logits)
        };
        if let Some(ref mut p) = profiler {
            p.add_sample(sample_t0.elapsed());
        }
        if next == 1 {
            break;
        }
        print!("{}", tokenizer.decode(token, next));
        let _ = io::stdout().flush();

        token = next;
        pos += 1;
    }
    println!();

    let elapsed = gen_start.elapsed().as_secs_f64();
    if let Some(p) = profiler {
        eprintln!(
            "Wall time for {} steps: {:.2} ms ({:.2} tok/s)",
            pos,
            elapsed * 1000.0,
            pos as f64 / elapsed.max(1e-9)
        );
        eprint!("{}", p.format_report());
    }
}
