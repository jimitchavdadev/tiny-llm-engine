use std::env;
use std::path::PathBuf;
use std::process;

pub struct CliArgs {
    pub model: Option<PathBuf>,
    pub tokenizer: Option<PathBuf>,
    pub prompt: String,
    pub steps: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub seed: u64,
    pub profile: bool,
    pub inspect_safetensors: Option<PathBuf>,
}

pub fn parse_args() -> Result<CliArgs, String> {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut out = CliArgs {
        model: None,
        tokenizer: None,
        prompt: String::from("Once upon a time"),
        steps: 64,
        temperature: 0.0,
        top_p: 0.9,
        seed: 42,
        profile: false,
        inspect_safetensors: None,
    };

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" | "-m" => {
                i += 1;
                out.model = Some(PathBuf::from(args.get(i).ok_or("--model requires value")?));
            }
            "--tokenizer" | "-z" => {
                i += 1;
                out.tokenizer = Some(PathBuf::from(args.get(i).ok_or("--tokenizer requires value")?));
            }
            "--prompt" | "-p" => {
                i += 1;
                out.prompt = args.get(i).ok_or("--prompt requires value")?.clone();
            }
            "--steps" | "-n" => {
                i += 1;
                out.steps = args.get(i).ok_or("--steps requires value")?.parse().map_err(|_| "bad --steps")?;
            }
            "--temp" | "-t" => {
                i += 1;
                out.temperature = args.get(i).ok_or("--temp requires value")?.parse().map_err(|_| "bad --temp")?;
            }
            "--top-p" => {
                i += 1;
                out.top_p = args.get(i).ok_or("--top-p requires value")?.parse().map_err(|_| "bad --top-p")?;
            }
            "--seed" => {
                i += 1;
                out.seed = args.get(i).ok_or("--seed requires value")?.parse().map_err(|_| "bad --seed")?;
            }
            "--profile" => out.profile = true,
            "--inspect-safetensors" => {
                i += 1;
                out.inspect_safetensors = Some(PathBuf::from(args.get(i).ok_or("--inspect-safetensors requires path")?));
            }
            "--help" | "-h" => {
                println!(
                    "Usage: tiny-llm-engine --model <path.bin> --tokenizer <tokenizer.bin> [options]\n\
                       --prompt <str>            Input prompt (default: 'Once upon a time')\n\
                       --steps <n>               Tokens to generate (default: 64)\n\
                       --temp <f32>              Temperature, 0 = greedy (default: 0.0)\n\
                       --top-p <f32>             Nucleus cutoff (default: 0.9)\n\
                       --seed <u64>              PRNG seed (default: 42)\n\
                       --profile                 Print stage-by-stage profiler report\n\
                       --inspect-safetensors <p> Inspect tensors in a .safetensors file"
                );
                process::exit(0);
            }
            other => return Err(format!("unknown argument: {}", other)),
        }
        i += 1;
    }

    Ok(out)
}
