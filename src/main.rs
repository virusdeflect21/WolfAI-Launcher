use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::env;
use std::fs::{self, OpenOptions};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{Ipv4Addr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

const WL6: [&str; 8] = [
    "AUDIOHED.WL6",
    "AUDIOT.WL6",
    "GAMEMAPS.WL6",
    "MAPHEAD.WL6",
    "VGADICT.WL6",
    "VGAGRAPH.WL6",
    "VGAHEAD.WL6",
    "VSWAP.WL6",
];
const MAX_HEADERS: usize = 8192;
const MAX_BODY: usize = 8192;
const MAX_LINE: usize = 1024;
const MAX_LOGS: usize = 180;
type Shared = Arc<Mutex<State>>;
type Result<T> = std::result::Result<T, String>;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Settings {
    folder: String,
    ai: bool,
    seed: u32,
    episode: u8,
    floor: u8,
    difficulty: u8,
    pace: String,
    model: String,
    benchmark_count: u8,
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            folder: String::new(),
            ai: true,
            seed: 0,
            episode: 1,
            floor: 1,
            difficulty: 0,
            pace: "1".into(),
            model: String::new(),
            benchmark_count: 12,
        }
    }
}
impl Settings {
    fn validate(&self) -> Result<PathBuf> {
        if self.seed > i32::MAX as u32 {
            return Err("Seed must be 0–2147483647.".into());
        }
        if !(1..=6).contains(&self.episode) {
            return Err("Episode must be 1–6.".into());
        }
        if !(1..=10).contains(&self.floor) {
            return Err("Floor must be 1–10.".into());
        }
        if self.difficulty > 3 {
            return Err("Select one of the four difficulties.".into());
        }
        if !["0.5", "1", "2", "4"].contains(&self.pace.as_str()) {
            return Err("Invalid playback pace.".into());
        }
        if ![12, 36].contains(&self.benchmark_count) {
            return Err("Benchmark size must be 12 or 36 runs.".into());
        }
        if self.folder.is_empty()
            || self.folder.len() > 4096
            || self.folder.chars().any(char::is_control)
        {
            return Err("Enter the path to a folder containing all eight WL6 files.".into());
        }
        check_wl6(Path::new(&self.folder))
    }

    fn model_path(&self) -> Result<Option<String>> {
        if self.model.is_empty() {
            return Ok(None);
        }
        if self.model.len() > 4096 || self.model.chars().any(char::is_control) {
            return Err("Enter a valid local model checkpoint path.".into());
        }
        let model = Path::new(&self.model)
            .canonicalize()
            .map_err(|_| "The selected model path cannot be opened.")?;
        let file = if model.is_dir() {
            model.join("model.safetensors.index.json")
        } else {
            model
        };
        let name = file
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();
        if !(name.ends_with(".safetensors") || name.ends_with(".safetensors.index.json"))
            || !file.metadata().is_ok_and(|m| m.is_file() && m.len() > 0)
        {
            return Err(
                "Choose a nonempty .safetensors checkpoint or a .safetensors.index.json file."
                    .into(),
            );
        }
        wsl_path(&file).map(Some)
    }

    fn bench_args(&self, folder: &str, id: &str) -> Vec<String> {
        vec![
            "benchmark".into(),
            "--assets".into(),
            folder.into(),
            "--seed".into(),
            self.seed.to_string(),
            "--count".into(),
            self.benchmark_count.to_string(),
            "--episode".into(),
            self.episode.to_string(),
            "--floor".into(),
            self.floor.to_string(),
            "--difficulty".into(),
            self.difficulty.to_string(),
            "--session".into(),
            id.into(),
        ]
    }

    fn args(&self, folder: &str, id: &str) -> Vec<String> {
        let mode = if self.ai { "ai" } else { "manual" };
        vec![
            "start".into(),
            "--assets".into(),
            folder.into(),
            "--mode".into(),
            mode.into(),
            "--seed".into(),
            self.seed.to_string(),
            "--episode".into(),
            self.episode.to_string(),
            "--floor".into(),
            self.floor.to_string(),
            "--difficulty".into(),
            self.difficulty.to_string(),
            "--pace".into(),
            self.pace.clone(),
            "--session".into(),
            id.into(),
        ]
    }
}
fn check_wl6(path: &Path) -> Result<PathBuf> {
    let abs = path
        .canonicalize()
        .map_err(|_| "That folder does not exist or cannot be opened.".to_owned())?;
    if !abs.is_dir() {
        return Err("Choose a folder, not a single WL6 file.".into());
    }
    let mut found = BTreeSet::new();
    let mut ambiguous = BTreeSet::new();
    for entry in fs::read_dir(&abs).map_err(|e| format!("Cannot read that folder: {e}"))? {
        let Ok(e) = entry else { continue };
        let name = e.file_name().to_string_lossy().to_ascii_uppercase();
        if WL6.contains(&name.as_str())
            && e.path()
                .metadata()
                .is_ok_and(|m| m.is_file() && m.len() > 0)
            && !found.insert(name.clone())
        {
            ambiguous.insert(name);
        }
    }
    if !ambiguous.is_empty() {
        return Err(format!(
            "Remove duplicate case variants: {}.",
            ambiguous.into_iter().collect::<Vec<_>>().join(", ")
        ));
    }
    let missing: Vec<_> = WL6.into_iter().filter(|p| !found.contains(*p)).collect();
    if missing.is_empty() {
        Ok(abs)
    } else {
        Err(format!("Missing or empty: {}.", missing.join(", ")))
    }
}
fn random_token() -> Result<String> {
    let mut bytes = [0_u8; 16];
    getrandom::fill(&mut bytes).map_err(|e| format!("Cannot obtain secure randomness: {e}"))?;
    Ok(bytes.iter().map(|x| format!("{x:02x}")).collect())
}
fn config_path() -> PathBuf {
    let dir = if cfg!(windows) {
        env::var_os("LOCALAPPDATA")
            .map(PathBuf::from)
            .or_else(|| env::var_os("USERPROFILE").map(PathBuf::from))
    } else {
        env::var_os("XDG_CONFIG_HOME")
            .map(PathBuf::from)
            .or_else(|| env::var_os("HOME").map(|home| PathBuf::from(home).join(".config")))
    };
    dir.unwrap_or_else(env::temp_dir)
        .join("WolfAI")
        .join("launcher.json")
}
fn save(path: &Path, data: &Settings) -> Result<()> {
    if let Some(dir) = path.parent() {
        fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    let tmp = path.with_extension(format!("{}.tmp", random_token()?));
    let bytes = serde_json::to_vec_pretty(data).map_err(|e| e.to_string())?;
    let result = (|| -> io::Result<()> {
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp)?
            .write_all(&bytes)?;
        fs::rename(&tmp, path)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result.map_err(|e| format!("Cannot save settings: {e}"))
}
fn read_settings(path: &Path) -> Settings {
    fs::File::open(path)
        .ok()
        .and_then(|f| serde_json::from_reader(f.take(8193)).ok())
        .unwrap_or_default()
}

struct Running {
    kind: &'static str,
    child: Child,
    session: Option<String>,
    stopping: bool,
}
struct State {
    root: PathBuf,
    config: PathBuf,
    settings: Settings,
    task: Option<Running>,
    last: String,
    logs: VecDeque<String>,
    quit_when_idle: bool,
}
impl State {
    fn log(&mut self, value: impl Into<String>) {
        if self.logs.len() == MAX_LOGS {
            self.logs.pop_front();
        }
        self.logs.push_back(value.into());
    }
    fn refresh(&mut self) {
        let Some(task) = self.task.as_mut() else {
            return;
        };
        match task.child.try_wait() {
            Ok(Some(code)) => {
                self.last = if code.success() {
                    format!("{} finished.", task.kind)
                } else {
                    format!("{} exited: {code}. Check the activity log.", task.kind)
                };
                self.task = None;
            }
            Ok(None) => {}
            Err(e) => {
                self.last = format!("Cannot check the backend process: {e}");
            }
        }
    }
    fn status(&mut self) -> Value {
        self.refresh();
        json!({"settings": self.settings, "running": self.task.as_ref().map(|t| t.kind),
              "can_stop": self.task.as_ref().is_some_and(|t| t.session.is_some() && !t.stopping),
              "message": self.last, "logs": self.logs, "windows": cfg!(windows)})
    }
}

fn wsl_path(path: &Path) -> Result<String> {
    if !cfg!(windows) {
        return path
            .to_str()
            .map(ToOwned::to_owned)
            .ok_or_else(|| "Folder path is not UTF-8.".into());
    }
    let raw = path.to_str().ok_or("Folder path is not UTF-8.")?;
    let raw = raw.strip_prefix(r"\\?\").unwrap_or(raw);
    let output = Command::new("wsl.exe")
        .args(["--exec", "wslpath", "-a", "-u", raw])
        .output()
        .map_err(|e| format!("WSL2 is required on Windows and wsl.exe could not run: {e}"))?;
    let value = String::from_utf8_lossy(&output.stdout);
    let value = value.trim_end_matches(['\r', '\n']);
    if output.status.success() && value.starts_with('/') && !value.chars().any(char::is_control) {
        Ok(value.to_owned())
    } else {
        Err("WSL could not translate the folder. Install a WSL2 Linux distribution and use a local drive path.".into())
    }
}
fn backend(root: &Path, args: &[String]) -> Result<Command> {
    let mut c = if cfg!(windows) {
        let root = wsl_path(root)?;
        let mut c = Command::new("wsl.exe");
        c.args(["--cd", &root, "--exec", "bash", "backend/backend.sh"]);
        c
    } else {
        let mut c = Command::new("bash");
        c.current_dir(root).arg("backend/backend.sh");
        c
    };
    c.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    Ok(c)
}

fn collect_log<R: Read + Send + 'static>(reader: R, state: Shared, prefix: &'static str) {
    thread::spawn(move || {
        let mut read = BufReader::new(reader);
        let mut line = Vec::new();
        loop {
            line.clear();
            match (&mut read)
                .take(MAX_LINE as u64)
                .read_until(b'\n', &mut line)
            {
                Ok(0) | Err(_) => break,
                Ok(_) => {
                    let msg = String::from_utf8_lossy(&line);
                    let msg: String = msg
                        .trim_end()
                        .chars()
                        .filter(|c| !c.is_control() || *c == '\t')
                        .collect();
                    if let Ok(mut s) = state.lock() {
                        s.log(format!("{prefix}{msg}"));
                    }
                }
            }
        }
    });
}
fn launch(
    state: &Shared,
    args: &[String],
    kind: &'static str,
    session: Option<String>,
    set: Option<Settings>,
) -> Result<Value> {
    let mut s = state.lock().unwrap();
    s.refresh();
    if s.task.is_some() {
        return Err("A setup or game session is already running.".into());
    }
    if let Some(data) = set {
        save(&s.config, &data)?;
        s.settings = data;
    }
    let mut command = backend(&s.root, args)?;
    let mut child = command
        .spawn()
        .map_err(|e| format!("Cannot start the backend: {e}"))?;
    if let Some(out) = child.stdout.take() {
        collect_log::<ChildStdout>(out, Arc::clone(state), "");
    }
    if let Some(err) = child.stderr.take() {
        collect_log(err, Arc::clone(state), "");
    }
    s.last = format!("{kind} started.");
    s.log(format!("[launcher] {kind} started."));
    s.task = Some(Running {
        kind,
        child,
        session,
        stopping: false,
    });
    Ok(s.status())
}
fn stop(state: &Shared, quit: bool) -> Result<Value> {
    let mut s = state.lock().unwrap();
    s.refresh();
    let Some(task) = s.task.as_ref() else {
        s.quit_when_idle = quit;
        return Ok(s.status());
    };
    let id = task
        .session
        .clone()
        .ok_or("Finish backend setup before closing the launcher.")?;
    if task.stopping {
        s.quit_when_idle |= quit;
        return Ok(s.status());
    }
    let args = ["stop".into(), "--session".into(), id.clone()];
    let mut stopper = backend(&s.root, &args)?
        .spawn()
        .map_err(|e| format!("Cannot stop the session: {e}"))?;
    if let Some(out) = stopper.stdout.take() {
        collect_log(out, Arc::clone(state), "");
    }
    if let Some(err) = stopper.stderr.take() {
        collect_log(err, Arc::clone(state), "");
    }
    let shared = Arc::clone(state);
    thread::spawn(move || {
        let stopped = (0..100)
            .find_map(|_| {
                let status = stopper.try_wait();
                match status {
                    Ok(None) => {
                        thread::sleep(Duration::from_millis(50));
                        None
                    }
                    Ok(Some(exit)) => Some(exit.success()),
                    Err(_) => Some(false),
                }
            })
            .unwrap_or_else(|| {
                let _ = stopper.kill();
                let _ = stopper.wait();
                false
            });
        if !stopped {
            if let Ok(mut s) = shared.lock() {
                if let Some(t) = s
                    .task
                    .as_mut()
                    .filter(|t| t.session.as_deref() == Some(id.as_str()))
                {
                    t.stopping = false;
                }
                s.quit_when_idle = false;
                s.last = "Could not stop the game. Check the log or close the game window.".into();
            }
        }
    });
    if let Some(t) = s.task.as_mut() {
        t.stopping = true;
    }
    s.last = "Stopping game…".into();
    s.quit_when_idle |= quit;
    Ok(s.status())
}
fn browse() -> Result<String> {
    let mut command = if cfg!(windows) {
        let mut c = Command::new("powershell.exe");
        c.args(["-NoProfile", "-STA", "-Command",
            "[Console]::OutputEncoding=[System.Text.Encoding]::UTF8; Add-Type -AssemblyName System.Windows.Forms; $d=New-Object Windows.Forms.FolderBrowserDialog; $d.Description='Choose your Wolfenstein 3D WL6 folder'; if ($d.ShowDialog() -eq 'OK') { [Console]::WriteLine($d.SelectedPath) }"]);
        c
    } else {
        let mut c = Command::new("zenity");
        c.args([
            "--file-selection",
            "--directory",
            "--title",
            "Choose your Wolfenstein 3D WL6 folder",
        ]);
        c
    };
    let out = command
        .output()
        .map_err(|_| "Folder picker unavailable. Paste the folder path in the box.".to_owned())?;
    Ok(if out.status.success() {
        String::from_utf8_lossy(&out.stdout)
            .trim_end_matches(['\r', '\n'])
            .to_string()
    } else {
        String::new()
    })
}

struct Request {
    method: String,
    path: String,
    headers: BTreeMap<String, String>,
    read_body: BufReader<TcpStream>,
}
fn bounded_line(r: &mut BufReader<TcpStream>, cap: usize) -> io::Result<String> {
    let mut line = Vec::new();
    let size = r.take((cap + 1) as u64).read_until(b'\n', &mut line)?;
    if size == 0 || size > cap || !line.ends_with(b"\r\n") {
        return Err(io::ErrorKind::InvalidData.into());
    }
    line.truncate(size - 2);
    String::from_utf8(line).map_err(|_| io::ErrorKind::InvalidData.into())
}
fn request(stream: &TcpStream) -> io::Result<Request> {
    let mut r = BufReader::new(stream.try_clone()?);
    let line = bounded_line(&mut r, MAX_LINE)?;
    let mut vals = line.split(' ');
    let (Some(method), Some(path), Some("HTTP/1.1"), None) =
        (vals.next(), vals.next(), vals.next(), vals.next())
    else {
        return Err(io::ErrorKind::InvalidData.into());
    };
    if !path.starts_with('/') || path.contains('?') || path.contains('#') {
        return Err(io::ErrorKind::InvalidData.into());
    }
    let mut headers = BTreeMap::new();
    let mut count = line.len() + 2;
    loop {
        let line = bounded_line(&mut r, MAX_LINE)?;
        count += line.len() + 2;
        if count > MAX_HEADERS {
            return Err(io::ErrorKind::InvalidData.into());
        }
        if line.is_empty() {
            break;
        }
        let (k, v) = line.split_once(':').ok_or(io::ErrorKind::InvalidData)?;
        if !k.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
            || headers
                .insert(k.to_ascii_lowercase(), v.trim().to_string())
                .is_some()
        {
            return Err(io::ErrorKind::InvalidData.into());
        }
    }
    if headers.contains_key("transfer-encoding") {
        return Err(io::ErrorKind::InvalidData.into());
    }
    Ok(Request {
        method: method.to_owned(),
        path: path.to_owned(),
        headers,
        read_body: r,
    })
}
fn respond(stream: &mut TcpStream, code: &str, mime: &str, content: &[u8]) -> io::Result<()> {
    write!(stream, "HTTP/1.1 {code}\r\nContent-Type: {mime}\r\nContent-Length: {}\r\nConnection: close\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nReferrer-Policy: no-referrer\r\nContent-Security-Policy: default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'\r\n\r\n",content.len())?;
    stream.write_all(content)
}
fn json_response(stream: &mut TcpStream, code: &str, value: Value) -> io::Result<()> {
    let bytes = serde_json::to_vec(&value)?;
    respond(stream, code, "application/json", &bytes)
}
fn header<'a>(r: &'a Request, key: &str) -> &'a str {
    r.headers.get(key).map(String::as_str).unwrap_or("")
}
fn handle(
    mut stream: TcpStream,
    addr: &str,
    origin: &str,
    token: &str,
    state: &Shared,
    picking: &AtomicBool,
) -> io::Result<()> {
    stream.set_read_timeout(Some(Duration::from_secs(3)))?;
    stream.set_write_timeout(Some(Duration::from_secs(3)))?;
    let mut req = match request(&stream) {
        Ok(r) => r,
        Err(_) => {
            return respond(
                &mut stream,
                "400 Bad Request",
                "text/plain",
                b"Invalid request.",
            )
        }
    };
    if header(&req, "host") != addr
        || (req.headers.contains_key("origin") && header(&req, "origin") != origin)
    {
        return respond(
            &mut stream,
            "403 Forbidden",
            "text/plain",
            b"Origin not allowed.",
        );
    }
    if req.method == "GET" {
        let static_file = match req.path.as_str() {
            "/" => Some(("text/html; charset=UTF-8", include_str!("../ui/index.html"))),
            "/app.js" => Some((
                "text/javascript; charset=UTF-8",
                include_str!("../ui/app.js"),
            )),
            "/style.css" => Some(("text/css; charset=UTF-8", include_str!("../ui/style.css"))),
            _ => None,
        };
        if let Some((mime, data)) = static_file {
            return respond(&mut stream, "200 OK", mime, data.as_bytes());
        }
    }
    if header(&req, "x-wolf-token") != token
        || (req.method == "POST" && header(&req, "origin") != origin)
    {
        return respond(
            &mut stream,
            "403 Forbidden",
            "text/plain",
            b"Open the launcher URL that the executable printed.",
        );
    }
    let len = if req.method == "POST" {
        match header(&req, "content-length").parse::<usize>() {
            Ok(n) if n <= MAX_BODY && header(&req, "content-type") == "application/json" => n,
            _ => {
                return respond(
                    &mut stream,
                    "400 Bad Request",
                    "text/plain",
                    b"Invalid JSON request.",
                )
            }
        }
    } else {
        0
    };
    let mut bytes = vec![0; len];
    req.read_body.read_exact(&mut bytes)?;
    let get_data =
        || serde_json::from_slice::<Settings>(&bytes).map_err(|_| "Invalid settings.".to_owned());
    let value: Result<Value> = (|| match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/api/status") => Ok(state.lock().unwrap().status()),
        ("POST", "/api/validate") => {
            let set = get_data()?;
            let p = set.validate()?;
            let mut s = state.lock().unwrap();
            save(&s.config, &set)?;
            s.settings = set;
            Ok(json!({"folder":p, "message":"All eight WL6 files found."}))
        }
        ("POST", "/api/browse") => {
            if picking.swap(true, Ordering::AcqRel) {
                return Err("A folder picker is already open.".into());
            }
            let folder = browse();
            picking.store(false, Ordering::Release);
            Ok(json!({"folder":folder?}))
        }
        ("POST", "/api/setup") => launch(state, &["setup".into()], "Backend setup", None, None),
        ("POST", "/api/start" | "/api/benchmark") => {
            let set = get_data()?;
            let folder = wsl_path(&set.validate()?)?;
            let session = random_token()?;
            let benchmark = req.path == "/api/benchmark";
            let mut args = if benchmark {
                set.bench_args(&folder, &session)
            } else {
                set.args(&folder, &session)
            };
            if benchmark || set.ai {
                if let Some(path) = set.model_path()? {
                    args.extend(["--model".into(), path]);
                }
            }
            let kind = if benchmark {
                "WolfAI benchmark"
            } else if set.ai {
                "WolfAI spectator"
            } else {
                "Manual game"
            };
            launch(state, &args, kind, Some(session), Some(set))
        }
        ("POST", "/api/stop") => stop(state, false),
        ("POST", "/api/quit") => stop(state, true),
        _ => return Err("Unknown launcher action.".into()),
    })();
    match value {
        Ok(v) => json_response(&mut stream, "200 OK", v),
        Err(e) => json_response(&mut stream, "400 Bad Request", json!({"error":e})),
    }
}

fn project_root(chosen: Option<PathBuf>) -> Result<PathBuf> {
    let mut paths = Vec::new();
    if let Some(root) = chosen {
        paths.push(root);
    } else {
        if let Ok(cwd) = env::current_dir() {
            paths.push(cwd);
        }
        if let Ok(exe) = env::current_exe() {
            paths.extend(exe.ancestors().skip(1).take(5).map(Path::to_path_buf));
        }
    }
    paths.into_iter().find(|p| p.join("backend/backend.sh").is_file())
         .ok_or("Cannot find backend/backend.sh. Extract the whole launcher next to the executable or use --root.")?
         .canonicalize().map_err(|e| e.to_string())
}
fn open_browser(url: &str) {
    let mut c = if cfg!(windows) {
        let mut c = Command::new("rundll32.exe");
        c.arg("url.dll,FileProtocolHandler");
        c
    } else {
        Command::new("xdg-open")
    };
    let _ = c
        .arg(url)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn();
}
fn run() -> Result<()> {
    let mut args = env::args_os().skip(1);
    let mut root = None;
    let mut no_open = false;
    while let Some(arg) = args.next() {
        match arg.to_str() {
            Some("--no-open") => no_open = true,
            Some("--root") => {
                root = Some(PathBuf::from(
                    args.next().ok_or("--root requires a folder.")?,
                ))
            }
            Some("--validate") => {
                let p = check_wl6(&PathBuf::from(
                    args.next().ok_or("--validate requires a folder.")?,
                ))?;
                println!("Valid WL6 folder: {}", p.display());
                return Ok(());
            }
            Some("--help" | "-h") => {
                println!("wolfai-launcher [--no-open] [--root FOLDER]\n                --validate WL6_FOLDER");
                return Ok(());
            }
            _ => return Err("Unknown argument. See --help.".into()),
        }
    }
    let root = project_root(root)?;
    let config = config_path();
    let state = Arc::new(Mutex::new(State {
        root,
        settings: read_settings(&config),
        config,
        task: None,
        last: "Ready.".into(),
        logs: VecDeque::new(),
        quit_when_idle: false,
    }));
    let socket = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
        .map_err(|e| format!("Cannot open local launcher: {e}"))?;
    socket.set_nonblocking(true).map_err(|e| e.to_string())?;
    let addr = socket.local_addr().map_err(|e| e.to_string())?.to_string();
    let origin = format!("http://{addr}");
    let token = random_token()?;
    let page = format!("{origin}/#{token}");
    println!("Open WolfAI Launcher: {page}");
    if !no_open {
        open_browser(&page);
    }
    let active = Arc::new(AtomicUsize::new(0));
    let picking = Arc::new(AtomicBool::new(false));
    loop {
        match socket.accept() {
            Ok((stream, from))
                if from.ip().is_loopback() && active.load(Ordering::Acquire) < 16 =>
            {
                let q = Arc::clone(&state);
                let pace = Arc::clone(&active);
                let picking = Arc::clone(&picking);
                let (addr, origin, token) = (addr.clone(), origin.clone(), token.clone());
                pace.fetch_add(1, Ordering::AcqRel);
                thread::spawn(move || {
                    let _ = handle(stream, &addr, &origin, &token, &q, &picking);
                    pace.fetch_sub(1, Ordering::AcqRel);
                });
            }
            Ok(_) => {}
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(30))
            }
            Err(e) => return Err(format!("Local listener stopped: {e}")),
        }
        let mut s = state.lock().unwrap();
        s.refresh();
        if s.quit_when_idle && s.task.is_none() && active.load(Ordering::Acquire) == 0 {
            break;
        }
    }
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("WolfAI Launcher: {e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn finds_all_wl6_and_rejects_empties() {
        let t = env::temp_dir().join(format!("wolf-test-{}", random_token().unwrap()));
        fs::create_dir(&t).unwrap();
        assert!(check_wl6(&t).unwrap_err().contains("VSWAP.WL6"));
        for f in WL6 {
            fs::write(t.join(f.to_ascii_lowercase()), [42]).unwrap();
        }
        assert!(check_wl6(&t).is_ok());
        fs::write(t.join("maphead.wl6"), []).unwrap();
        assert!(check_wl6(&t).unwrap_err().contains("MAPHEAD.WL6"));
        fs::remove_dir_all(t).unwrap();
    }
    #[test]
    fn refuses_out_of_range_and_passes_folder_as_one_argument() {
        assert!(Settings {
            episode: 7,
            ..Settings::default()
        }
        .validate()
        .unwrap_err()
        .contains("Episode"));
        let s = Settings {
            ai: false,
            floor: 10,
            ..Settings::default()
        };
        let a = s.args("/tmp/wolf six ; no shell", "00");
        assert_eq!(a[2], "/tmp/wolf six ; no shell");
        assert_eq!(a[4], "manual");
        assert_eq!(a[10], "10");
    }
    #[test]
    fn config_updates_and_log_bound() {
        let t = env::temp_dir().join(format!("wolf-settings-{}", random_token().unwrap()));
        let path = t.join("test.json");
        save(
            &path,
            &Settings {
                seed: 17,
                ..Settings::default()
            },
        )
        .unwrap();
        save(
            &path,
            &Settings {
                seed: 19,
                ..Settings::default()
            },
        )
        .unwrap();
        assert_eq!(read_settings(&path).seed, 19);
        fs::remove_dir_all(t).unwrap();
    }
}
