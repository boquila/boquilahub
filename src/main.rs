use boquilahub::cli::Cli;
use clap::Parser;

fn main() {
    // Let clap handle --version, --help and invalid arguments before starting Tokio.
    run(Cli::parse());
}

#[tokio::main(worker_threads = 4)]
async fn run(cli: Cli) {
    if cli.command.is_none() {
        #[cfg(all(windows, not(debug_assertions)))]
        unsafe {
            winapi::um::wincon::FreeConsole();
        }
        boquilahub::gui::Gui::run();
    } else {
        cli.run().await;
    }
}
