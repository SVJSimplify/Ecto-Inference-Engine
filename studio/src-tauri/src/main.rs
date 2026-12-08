//! Ecto Studio: a native window around the engine. It starts the bundled `ecto` binary as
//! `ecto serve` on a local port, shows the Studio app (studio/app, React), and stops the engine
//! when the window closes (otherwise it would keep holding the GPU). Updates come through the
//! signed updater plugin; the app checks for them itself (studio/app/src/updater.ts).
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::sync::Mutex;
use tauri::{Manager, RunEvent};
use tauri_plugin_shell::{process::CommandChild, ShellExt};

const PORT: &str = "7432";

struct Engine(Mutex<Option<CommandChild>>);

fn main() {
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_shell::init())
        .plugin(tauri_plugin_process::init())
        .plugin(tauri_plugin_updater::Builder::new().build())
        .manage(Engine(Mutex::new(None)))
        .setup(|app| {
            let cmd = app
                .shell()
                .sidecar("ecto")?
                .args(["serve", "--host", "127.0.0.1", "--port", PORT, "--workers", "auto"]);
            let (_rx, child) = cmd.spawn()?;
            *app.state::<Engine>().0.lock().unwrap() = Some(child);
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("failed to build Ecto Studio");

    app.run(|handle, event| {
        if let RunEvent::ExitRequested { .. } = event {
            if let Some(child) = handle.state::<Engine>().0.lock().unwrap().take() {
                let _ = child.kill();
            }
        }
    });
}
