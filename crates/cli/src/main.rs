use clap::Parser;

#[derive(Parser)]
#[command(version, about = "Scene-linear camera RAW development")]
struct Cli {}

fn main() {
    Cli::parse();
}
