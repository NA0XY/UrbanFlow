#!/usr/bin/env python
# coding: utf-8

# # 🌊 UrbanFlow: Model Training & Experiments (Phase 7-8)
# 
# | Item | Detail |
# |---|---|
# | **Compute Env** | Local Jupyter Server (GPU Required) |
# | **Storage Env** | Repo-local storage (`<repo>/local_stage/`) synced via `rclone` |
# 
# This notebook handles:
# 1. Selective data fetching from Google Drive (only required files).
# 2. ST-GNN Model Training.
# 3. Model Evaluation & Experiments.
# 4. Syncing results/weights back to Drive.
# 

# ---
# ## Cell 4.5 · Verify rclone Setup  🟢 CPU-Light
# Check that the `rclone` binary exists and that the `gdrive:` remote is configured before staging data.

# In[1]:


# ===========================================================
# Cell 4.5: Verify rclone binary and remote
# Compute: 🟢 CPU-Light
# ===========================================================
import json, os, shutil, subprocess
from pathlib import Path

if 'run_streamed_command' not in globals():
    def run_streamed_command(command, label, cwd=None, env=None, heartbeat_seconds=10, display_key=None, shell=False):
        proc = subprocess.run(command, cwd=cwd, env=env, shell=shell, text=True, capture_output=True)
        if proc.stdout:
            print(proc.stdout, end='')
        if proc.stderr:
            print(proc.stderr, end='')
        return proc.returncode, 0.0

def get_rclone_binary_path():
    candidate = shutil.which('rclone')
    if candidate:
        return candidate
    fallback = Path.home() / 'bin' / 'rclone'
    return str(fallback) if fallback.exists() else None

def list_rclone_remotes():
    rclone_bin = get_rclone_binary_path()
    if not rclone_bin:
        return []
    proc = subprocess.run([rclone_bin, 'listremotes'], capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stderr, end='')
        return []
    return [line.strip().rstrip(':') for line in proc.stdout.splitlines() if line.strip()]

rclone_bin = get_rclone_binary_path()
print(f'🧰 rclone binary: {rclone_bin or "not found"}')
if rclone_bin:
    rc, _ = run_streamed_command([rclone_bin, 'version'], 'rclone version', heartbeat_seconds=8)
    if rc != 0:
        raise RuntimeError('rclone binary exists but failed to execute.')

remotes = list_rclone_remotes()
print(f'🔌 Configured remotes: {remotes if remotes else "none"}')
if 'gdrive' in remotes:
    print('✅ rclone remote "gdrive" is configured.')
else:
    print('⚠️  rclone remote "gdrive" is not configured yet.')
    print('Run this in a terminal, not in a notebook cell:')
    print('  ~/bin/rclone config')
    print('Then create a remote named exactly: gdrive')
    print('You can re-run this cell after configuration.')


# ---
# ## Cell 1 · Storage & Codebase Setup  🟢 CPU-Light

# In[2]:


import os, sys, subprocess, time, platform, shutil, threading, selectors
from pathlib import Path
from IPython.display import HTML, display, update_display

# ── 1. Codebase Setup ───────────────────────────────────────────────────────
REPO_NAME = 'Geospatial-Urban-Flood-Analytics'
BRANCH    = 'newarch'

def resolve_repo_dir(repo_name):
    cwd = Path.cwd()
    if (cwd / '.git').exists():
        return cwd
    nested = cwd / repo_name
    if (nested / '.git').exists():
        return nested
    return nested

def ensure_repo(repo_dir, repo_name, branch):
    if (repo_dir / '.git').exists():
        status = subprocess.run(
            ['git', '-C', str(repo_dir), 'status', '--porcelain', '--untracked-files=no'],
            capture_output=True,
            text=True,
            check=True,
        )
        if status.stdout.strip():
            print(f'⚠️ Repo ready at {repo_dir}, but worktree is dirty. Skipping auto-pull for {branch}.')
        else:
            print(f'✅ Repo ready at {repo_dir}. Pulling latest ({branch}) …')
            subprocess.run(['git', '-C', str(repo_dir), 'pull', 'origin', branch], check=True)
        return repo_dir

    token = os.environ.get('GITHUB_TOKEN')
    if not token:
        raise RuntimeError(
            'Repository checkout not found. Start Jupyter from the repo root, '
            'or set GITHUB_TOKEN before running this notebook.'
        )

    url = f'https://{token}@github.com/NA0XY/{repo_name}.git'
    print(f'📥 Cloning {repo_name} ({branch}) into {repo_dir} …')
    subprocess.run(['git', 'clone', '-b', branch, url, str(repo_dir)], check=True)
    return repo_dir

REPO_DIR = ensure_repo(resolve_repo_dir(REPO_NAME), REPO_NAME, BRANCH)
os.chdir(str(REPO_DIR))
print(f'📂 CWD:  {os.getcwd()}')
sys.path.insert(0, str(REPO_DIR / 'utils'))
from training_viz import render_training_dashboard_html, summarize_training_state

def format_bytes(num_bytes):
    value = float(num_bytes)
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if value < 1024.0 or unit == 'TB':
            return f'{value:.1f} {unit}'
        value /= 1024.0

def sample_resource_usage():
    snapshot = {
        'cpu_percent': None,
        'ram_used': None,
        'ram_total': None,
        'ram_percent': None,
        'gpu_name': None,
        'gpu_util': None,
        'gpu_mem_used': None,
        'gpu_mem_total': None,
        'gpu_temp': None,
    }
    try:
        import psutil
        vm = psutil.virtual_memory()
        snapshot['cpu_percent'] = psutil.cpu_percent(interval=0.1)
        snapshot['ram_used'] = vm.used
        snapshot['ram_total'] = vm.total
        snapshot['ram_percent'] = vm.percent
    except Exception:
        pass

    if shutil.which('nvidia-smi'):
        try:
            gpu_raw = subprocess.check_output(
                [
                    'nvidia-smi',
                    '--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu',
                    '--format=csv,noheader,nounits',
                ],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip().splitlines()[0]
            parts = [part.strip() for part in gpu_raw.split(',')]
            snapshot['gpu_name'] = parts[0]
            snapshot['gpu_util'] = float(parts[1]) if parts[1] else None
            snapshot['gpu_mem_used'] = float(parts[2]) * 1024 * 1024 if parts[2] else None
            snapshot['gpu_mem_total'] = float(parts[3]) * 1024 * 1024 if parts[3] else None
            snapshot['gpu_temp'] = float(parts[4]) if parts[4] else None
        except Exception:
            pass
    return snapshot

def format_resource_usage(snapshot):
    cpu = 'n/a' if snapshot['cpu_percent'] is None else f"{snapshot['cpu_percent']:.1f}%"
    if snapshot['ram_total']:
        ram = f"{format_bytes(snapshot['ram_used'])} / {format_bytes(snapshot['ram_total'])} ({snapshot['ram_percent']:.1f}%)"
    else:
        ram = 'n/a'
    if snapshot['gpu_name']:
        gpu_mem = 'n/a'
        if snapshot['gpu_mem_total']:
            gpu_mem = f"{format_bytes(snapshot['gpu_mem_used'])} / {format_bytes(snapshot['gpu_mem_total'])}"
        gpu = (
            f"{snapshot['gpu_name']} | util {snapshot['gpu_util']:.0f}% | "
            f"mem {gpu_mem} | temp {snapshot['gpu_temp']:.0f}C"
        )
    else:
        gpu = 'n/a'
    return f"CPU: {cpu}\nRAM: {ram}\nGPU: {gpu}"

def print_resource_snapshot(label='Resource Snapshot'):
    snapshot = sample_resource_usage()
    print(label)
    print(format_resource_usage(snapshot))
    return snapshot

_RESOURCE_MONITOR = {'thread': None, 'stop_event': None}

def start_resource_monitor(label='System Monitor', refresh_seconds=5):
    stop_resource_monitor()
    stop_event = threading.Event()
    display_id = f"resource_monitor_{int(time.time())}"
    display('', display_id=display_id)

    def _loop():
        while not stop_event.is_set():
            body = f"{label} | {time.strftime('%H:%M:%S')}\n{format_resource_usage(sample_resource_usage())}"
            update_display(body, display_id=display_id)
            stop_event.wait(refresh_seconds)

    thread = threading.Thread(target=_loop, daemon=True)
    thread.start()
    _RESOURCE_MONITOR['thread'] = thread
    _RESOURCE_MONITOR['stop_event'] = stop_event
    return display_id

def stop_resource_monitor():
    stop_event = _RESOURCE_MONITOR.get('stop_event')
    thread = _RESOURCE_MONITOR.get('thread')
    if stop_event is not None:
        stop_event.set()
    if thread is not None and thread.is_alive():
        thread.join(timeout=1)
    _RESOURCE_MONITOR['thread'] = None
    _RESOURCE_MONITOR['stop_event'] = None

_TRAINING_DASHBOARD = {'thread': None, 'stop_event': None}

def start_training_dashboard(resume_dir_getter, label='Neural Flood Pulse', refresh_seconds=4):
    stop_training_dashboard()
    stop_event = threading.Event()
    display_id = f"training_dashboard_{int(time.time())}"
    display(HTML('<div>Preparing training dashboard…</div>'), display_id=display_id)

    def _loop():
        while not stop_event.is_set():
            try:
                resume_dir = Path(resume_dir_getter())
                summary = summarize_training_state(resume_dir)
                resources = sample_resource_usage()
                body = render_training_dashboard_html(summary, resources, label=label)
                update_display(HTML(body), display_id=display_id)
            except Exception as exc:
                update_display(HTML(f'<pre>Training dashboard error: {exc}</pre>'), display_id=display_id)
            stop_event.wait(refresh_seconds)

    thread = threading.Thread(target=_loop, daemon=True)
    thread.start()
    _TRAINING_DASHBOARD['thread'] = thread
    _TRAINING_DASHBOARD['stop_event'] = stop_event
    return display_id

def stop_training_dashboard():
    stop_event = _TRAINING_DASHBOARD.get('stop_event')
    thread = _TRAINING_DASHBOARD.get('thread')
    if stop_event is not None:
        stop_event.set()
    if thread is not None and thread.is_alive():
        thread.join(timeout=1)
    _TRAINING_DASHBOARD['thread'] = None
    _TRAINING_DASHBOARD['stop_event'] = None

def run_streamed_command(command, label, cwd=None, env=None, heartbeat_seconds=10, display_key=None, shell=False, log_path=None):
    display_id = display_key or f"cmd_{label.lower().replace(' ', '_')}_{int(time.time())}"
    display('', display_id=display_id)
    started = time.time()
    last_line = ''
    last_update = started
    log_file = None
    if log_path is not None:
        log_path = Path(log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_file = log_path.open('w', encoding='utf-8')
    proc = subprocess.Popen(
        command,
        cwd=cwd,
        env=env,
        shell=shell,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        universal_newlines=True,
    )
    selector = selectors.DefaultSelector()
    selector.register(proc.stdout, selectors.EVENT_READ)
    try:
        while True:
            events = selector.select(timeout=1)
            if events:
                char = proc.stdout.read(1)
                if char == '':
                    if proc.poll() is not None:
                        break
                    continue
                if char == '\r':
                    update_display(
                        f"{label} | elapsed {time.time() - started:.0f}s\n{last_line}\n{format_resource_usage(sample_resource_usage())}",
                        display_id=display_id,
                    )
                    last_line = ''
                    last_update = time.time()
                elif char == '\n':
                    if last_line.strip():
                        print(f"   | {last_line}")
                        if log_file is not None:
                            log_file.write(last_line + '\n')
                            log_file.flush()
                    last_line = ''
                    last_update = time.time()
                else:
                    last_line += char
            else:
                if proc.poll() is not None:
                    break
                if time.time() - last_update >= heartbeat_seconds:
                    heartbeat_line = last_line if last_line.strip() else '(working, waiting for new output...)'
                    update_display(
                        f"{label} | heartbeat | elapsed {time.time() - started:.0f}s\n{heartbeat_line}\n{format_resource_usage(sample_resource_usage())}",
                        display_id=display_id,
                    )
                    last_update = time.time()
        if last_line.strip():
            print(f"   | {last_line}")
            if log_file is not None:
                log_file.write(last_line + '\n')
                log_file.flush()
        elapsed = time.time() - started
        final_status = 'SUCCESS' if proc.returncode == 0 else f'FAILED ({proc.returncode})'
        final_body = f"{label} | {final_status} | elapsed {elapsed:.0f}s\n{format_resource_usage(sample_resource_usage())}"
        update_display(final_body, display_id=display_id)
        print(final_body)
        if log_file is not None:
            log_file.write('\n' + final_body + '\n')
            log_file.flush()
        return proc.returncode, elapsed
    finally:
        selector.close()
        if log_file is not None:
            log_file.close()

# ── 2. Configuration ────────────────────────────────────────────────────────
TARGET_CITY = os.environ.get('TARGET_CITY', 'bengaluru').lower()
VENV_KERNEL_NAME = 'urbanflow-training-server'
VENV_KERNEL_DISPLAY = 'Python (UrbanFlow Training Server)'
VENV_DIR = REPO_DIR / '.venvs' / 'urbanflow-training-server'
VENV_BIN_DIR = VENV_DIR / ('Scripts' if os.name == 'nt' else 'bin')
VENV_PYTHON = VENV_BIN_DIR / ('python.exe' if os.name == 'nt' else 'python')
VENV_STAMP = VENV_DIR / '.install_stamp.json'

# Local staging area (fast disk)
LOCAL_STAGE = REPO_DIR / 'local_stage'
LOCAL_STAGE.mkdir(parents=True, exist_ok=True)
LOCAL_DATA = LOCAL_STAGE / 'data'
DATA_DIR = str(LOCAL_DATA)
print(f'📂 LOCAL_DATA: {DATA_DIR}')
print(f'🏙️ TARGET_CITY: {TARGET_CITY}')
print(f'🧠 Current kernel: {sys.executable}')
print(f'🐍 VENV: {VENV_PYTHON}')
print('📊 Use print_resource_snapshot() for a one-shot view, or start_resource_monitor() for a live panel.')


# ---
# ## Cell 2 · Dependency Installation  🟢 CPU-Light

# In[3]:


# ===========================================================
# Cell 2: Install Dependencies into persistent venv
# Compute: 🟢 CPU-Light
# ===========================================================
import hashlib, json, os, platform, shutil, subprocess, sys
from pathlib import Path

if 'REPO_DIR' not in globals():
    cwd = Path.cwd()
    if (cwd / '.git').exists():
        REPO_DIR = cwd
    elif (cwd / 'Geospatial-Urban-Flood-Analytics' / '.git').exists():
        REPO_DIR = cwd / 'Geospatial-Urban-Flood-Analytics'
    else:
        raise RuntimeError('Could not resolve REPO_DIR. Re-run Cell 1 from the repo root.')

if 'VENV_DIR' not in globals():
    VENV_KERNEL_NAME = 'urbanflow-training-server'
    VENV_KERNEL_DISPLAY = 'Python (UrbanFlow Training Server)'
    VENV_DIR = REPO_DIR / '.venvs' / 'urbanflow-training-server'
    VENV_BIN_DIR = VENV_DIR / ('Scripts' if os.name == 'nt' else 'bin')
    VENV_PYTHON = VENV_BIN_DIR / ('python.exe' if os.name == 'nt' else 'python')
    VENV_STAMP = VENV_DIR / '.install_stamp.json'

EXTRA_PACKAGES = [
    'osmnx', 'h3', 'geopandas', 'rasterio', 'scipy', 'pyarrow', 'pyyaml',
    'requests-cache', 'retry-requests', 'openmeteo-requests', 'folium', 'termcolor',
    'pystac_client', 'planetary_computer', 'transformers', 'torch', 'beautifulsoup4', 'ipykernel',
    'dateparser', 'fiona', 'tqdm'
]
PYG_OPTIONAL_PACKAGES = ['pyg_lib', 'torch_scatter', 'torch_sparse', 'torch_cluster', 'torch_spline_conv']

glibc_ver = platform.libc_ver()[1] or '0.0'
glibc_parts = tuple(int(part) for part in glibc_ver.split('.'))
pyg_extension_mode = 'optional_extensions' if glibc_parts >= (2, 32) else 'core_only'
print(f'🔧 glibc detected: {glibc_ver}  |  PyG mode: {pyg_extension_mode}')

requirements_hash = hashlib.sha256((REPO_DIR / 'requirements.txt').read_bytes()).hexdigest()
runtime_has_gpu = shutil.which('nvidia-smi') is not None and subprocess.run(
    ['nvidia-smi'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
).returncode == 0
desired_stamp = {
    'requirements_hash': requirements_hash,
    'extra_packages': EXTRA_PACKAGES,
    'pyg_extension_mode': pyg_extension_mode,
    'runtime': 'gpu' if runtime_has_gpu else 'cpu',
}

if not VENV_PYTHON.exists():
    print(f'📦 Creating venv at {VENV_DIR} …')
    rc, _ = run_streamed_command([sys.executable, '-m', 'venv', str(VENV_DIR)], 'Create Training Venv', cwd=str(REPO_DIR))
    if rc != 0:
        raise RuntimeError('Failed to create training venv.')

installed_stamp = None
if VENV_STAMP.exists():
    try:
        installed_stamp = json.loads(VENV_STAMP.read_text(encoding='utf-8'))
    except json.JSONDecodeError:
        installed_stamp = None

reuse_existing = bool(installed_stamp) and all(
    installed_stamp.get(key) == value for key, value in desired_stamp.items()
)

if reuse_existing:
    print(f'✅ Reusing existing venv: {VENV_PYTHON}')
else:
    pip_cmd = [str(VENV_PYTHON), '-m', 'pip']
    print('Installing base requirements into venv …')
    rc, _ = run_streamed_command(pip_cmd + ['install', '--upgrade', 'pip', 'setuptools', 'wheel'], 'Upgrade Pip Toolchain', cwd=str(REPO_DIR), heartbeat_seconds=15)
    if rc != 0:
        raise RuntimeError('Failed to upgrade pip/setuptools/wheel in venv.')
    rc, _ = run_streamed_command(pip_cmd + ['install', '-r', str(REPO_DIR / 'requirements.txt')], 'Install Base Requirements', cwd=str(REPO_DIR), heartbeat_seconds=15)
    if rc != 0:
        raise RuntimeError('Failed to install base requirements in venv.')
    print('Installing geospatial and training extras into venv …')
    rc, _ = run_streamed_command(pip_cmd + ['install', *EXTRA_PACKAGES], 'Install Extra Packages', cwd=str(REPO_DIR), heartbeat_seconds=15)
    if rc != 0:
        raise RuntimeError('Failed to install extra packages in venv.')

    torch_info = json.loads(subprocess.check_output(
        [
            str(VENV_PYTHON), '-c',
            "import json, torch; "
            "cuda_ver = torch.version.cuda; "
            "cuda_tag = 'cpu' if not cuda_ver else 'cu' + ''.join(cuda_ver.split('.')); "
            "print(json.dumps({'torch_version': torch.__version__.split('+')[0], 'cuda_tag': cuda_tag, 'torch_cuda': cuda_ver}))"
        ],
        text=True,
    ))
    pyg_url = f"https://data.pyg.org/whl/torch-{torch_info['torch_version']}+{torch_info['cuda_tag']}.html"
    print(f"Installing torch_geometric for torch {torch_info['torch_version']} + {torch_info['cuda_tag']} …")
    rc, _ = run_streamed_command(
        pip_cmd + ['install', '--prefer-binary', '--only-binary', ':all:', 'torch_geometric', '-f', pyg_url],
        'Install torch_geometric',
        cwd=str(REPO_DIR),
        heartbeat_seconds=15,
    )
    if rc != 0:
        raise RuntimeError('Failed to install torch_geometric in venv.')
    if pyg_extension_mode == 'optional_extensions':
        print('Installing optional PyG extension wheels …')
        rc, _ = run_streamed_command(
            pip_cmd + [
                'install', '--prefer-binary', '--only-binary', ':all:',
                *PYG_OPTIONAL_PACKAGES,
                '-f', pyg_url,
            ],
            'Install Optional PyG Extensions',
            cwd=str(REPO_DIR),
            heartbeat_seconds=15,
        )
        if rc != 0:
            raise RuntimeError('Failed to install optional PyG extension wheels.')
    else:
        print('Skipping optional PyG extension wheels on glibc < 2.32; using torch_geometric core path.')
        run_streamed_command(pip_cmd + ['uninstall', '-y', *PYG_OPTIONAL_PACKAGES], 'Remove Incompatible PyG Extensions', cwd=str(REPO_DIR), heartbeat_seconds=15)
    desired_stamp.update(torch_info)
    VENV_STAMP.write_text(json.dumps(desired_stamp, indent=2), encoding='utf-8')

print(f'Registering Jupyter kernel: {VENV_KERNEL_DISPLAY} …')
rc, _ = run_streamed_command(
    [
        str(VENV_PYTHON), '-m', 'ipykernel', 'install', '--user',
        '--name', VENV_KERNEL_NAME,
        '--display-name', VENV_KERNEL_DISPLAY,
    ],
    'Register Venv Kernel',
    cwd=str(REPO_DIR),
)
if rc != 0:
    raise RuntimeError('Failed to register Jupyter kernel for venv.')
venv_exec = subprocess.check_output([str(VENV_PYTHON), '-c', 'import sys; print(sys.executable)'], text=True).strip()
print(f'✅ Venv ready: {VENV_PYTHON}')
print(f'✅ Registered kernel: {VENV_KERNEL_DISPLAY}')
print(f'   Venv interpreter: {venv_exec}')
if Path(sys.executable).resolve() != Path(venv_exec).resolve():
    print('⚠️  This notebook is still running on the base kernel.')
    print(f'   Switch Jupyter kernel to: {VENV_KERNEL_DISPLAY}')


# ---
# ## Cell 3 · Environment Pre-Flight Check  🟢 CPU-Light

# In[4]:


# ===========================================================
# Cell 3: Environment & Smoke-Mode Check  (Step 9)
# Compute: 🟢 CPU-Light
# ===========================================================
import json, os, subprocess, sys
from pathlib import Path

if 'REPO_DIR' not in globals():
    cwd = Path.cwd()
    if (cwd / '.git').exists():
        REPO_DIR = cwd
    elif (cwd / 'Geospatial-Urban-Flood-Analytics' / '.git').exists():
        REPO_DIR = cwd / 'Geospatial-Urban-Flood-Analytics'
    else:
        raise RuntimeError('Could not resolve REPO_DIR. Re-run Cell 1 from the repo root.')

if 'VENV_DIR' not in globals():
    VENV_DIR = REPO_DIR / '.venvs' / 'urbanflow-training-server'
    VENV_BIN_DIR = VENV_DIR / ('Scripts' if os.name == 'nt' else 'bin')
    VENV_PYTHON = VENV_BIN_DIR / ('python.exe' if os.name == 'nt' else 'python')

if not VENV_PYTHON.exists():
    raise RuntimeError('Venv not found. Run Cell 2 first.')

subprocess_env = os.environ.copy()
subprocess_env['PYTHONIOENCODING'] = 'utf-8'
subprocess_env['PYTHONUTF8'] = '1'

env_check_code = """
import json
import sys
sys.path.insert(0, r'__UTILS_PATH__')
from env_check import run_all
report = run_all()
print('__ENV_REPORT_JSON__')
print(json.dumps(report))
""".replace('__UTILS_PATH__', str(REPO_DIR / 'utils'))

proc = subprocess.run(
    [str(VENV_PYTHON), '-c', env_check_code],
    cwd=str(REPO_DIR),
    capture_output=True,
    text=True,
    env=subprocess_env,
)
print(proc.stdout, end='')
if proc.stderr:
    print(proc.stderr, end='', file=sys.stderr)
if proc.returncode != 0:
    raise RuntimeError(f'Env check failed with code {proc.returncode}. See stderr above.')
marker = '__ENV_REPORT_JSON__\n'
if marker not in proc.stdout:
    raise RuntimeError('Failed to capture env report JSON from venv check.')
env_report = json.loads(proc.stdout.split(marker, 1)[1].strip())


# ---
# ## Cell 4 · Stage Data: Drive → Local Server  🟡 CPU-Heavy
# Copies required datasets from Drive to fast server-local storage
# (`REPO_DIR / 'local_stage'`). Training will read from here instead
# of the slow Drive mount. Results are synced back in Cell 6.

# In[5]:


import os, subprocess, time, platform
from pathlib import Path

# ── 1. Configuration ────────────────────────────────────────────────────────
TARGET_CITY = os.environ.get('TARGET_CITY', TARGET_CITY if 'TARGET_CITY' in globals() else 'bengaluru').lower()
REPO_NAME = 'Geospatial-Urban-Flood-Analytics'
BRANCH    = 'newarch'

# Local staging area (fast disk)
LOCAL_STAGE = REPO_DIR / 'local_stage'
LOCAL_STAGE.mkdir(parents=True, exist_ok=True)
LOCAL_DATA = LOCAL_STAGE / 'data'

# ── 2. Selective Fetching via rclone (No Mount Needed) ──────────────────────
def fetch_required_data(city):
    print(f'📥 Selectively fetching data for {city} from Drive …')
    print_resource_snapshot('Fetch Start Snapshot')

    def describe_local_target(path_obj):
        if not path_obj.exists():
            return 'missing'
        if path_obj.is_dir():
            files = sum(1 for p in path_obj.rglob('*') if p.is_file())
            size = sum(p.stat().st_size for p in path_obj.rglob('*') if p.is_file())
            return f'{files} files, {format_bytes(size)}'
        return format_bytes(path_obj.stat().st_size)
    
    required_paths = [
        f'data/raw/{city}/{city}_hex_grid_enriched.geojson',
        f'data/processed/{city}/{city}_surface_edges.parquet',
        f'data/processed/{city}/weather_high_res/{city}_hourly_weather_nodes.parquet',
        f'data/processed/{city}/weather_high_res/{city}_hex_weather_mapping.parquet',
        f'data/hydrologic_components/{city}/openmeteo/',
    ]
    
    for path in required_paths:
        local_rel = Path(path)
        if local_rel.parts and local_rel.parts[0] == 'data':
            local_rel = Path(*local_rel.parts[1:])
        remote_path = f'gdrive:UrbanFlow_Data/{path}'
        if path.endswith('/'):
            dest = LOCAL_DATA / local_rel
            dest.mkdir(parents=True, exist_ok=True)
            print(f'   -> Copying directory: {path} …')
            rc, _ = run_streamed_command(
                ['rclone', 'copy', '--progress', '--stats=10s', '--stats-one-line', remote_path, str(dest)],
                f"Fetch {Path(path.rstrip('/')).name}",
                cwd=str(REPO_DIR) if 'REPO_DIR' in globals() else None,
                heartbeat_seconds=12,
            )
            if rc != 0:
                raise RuntimeError(f'Failed to copy directory: {path}')
            print(f'   -> Local verify: {dest} [{describe_local_target(dest)}]')
        else:
            dest = LOCAL_DATA / local_rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            print(f'   -> Copying file: {path} …')
            rc, _ = run_streamed_command(
                ['rclone', 'copy', '--progress', '--stats=10s', '--stats-one-line', remote_path, str(dest.parent)],
                f'Fetch {Path(path).name}',
                cwd=str(REPO_DIR) if 'REPO_DIR' in globals() else None,
                heartbeat_seconds=12,
            )
            if rc != 0:
                raise RuntimeError(f'Failed to copy file: {path}')
            print(f'   -> Local verify: {dest} [{describe_local_target(dest)}]')
    
    print('✅ Selective fetch complete.')
    print_resource_snapshot('Fetch End Snapshot')

# -- 2.1 Install rclone if missing --
_rclone_bin = Path.home() / 'bin' / 'rclone'
if subprocess.run(['which', 'rclone'], capture_output=True).returncode != 0 and not _rclone_bin.exists():
    print('   Downloading rclone binary …')
    _arch = 'amd64' if platform.machine() in ('x86_64', 'AMD64') else 'arm64'
    rc, _ = run_streamed_command(
        f'mkdir -p {Path.home()}/bin && curl -Lo /tmp/rclone.zip "https://downloads.rclone.org/rclone-current-linux-{_arch}.zip" && '
        f'cd /tmp && unzip -o rclone.zip && cp /tmp/rclone-*/rclone {_rclone_bin} && chmod +x {_rclone_bin}',
        'Install rclone',
        shell=True,
        heartbeat_seconds=12,
    )
    if rc != 0:
        raise RuntimeError('Failed to install rclone binary.')
if str(_rclone_bin.parent) not in os.environ.get('PATH', ''):
    os.environ['PATH'] = str(_rclone_bin.parent) + ':' + os.environ.get('PATH', '')

# -- 2.2 Execute Fetch --
remotes = list_rclone_remotes() if 'list_rclone_remotes' in globals() else []
if 'gdrive' not in remotes:
    raise RuntimeError('rclone remote "gdrive" is not configured. Run Cell 4.5 and configure rclone first.')

try:
    fetch_required_data(TARGET_CITY)
except Exception as e:
    print(f'❌ Fetch failed: {e}')
    print('💡 Ensure rclone is configured with a "gdrive" remote pointing to the root of your UrbanFlow data.')

# ── 3. Repo Logic ───────────────────────────────────────────────────────────
if 'resolve_repo_dir' not in globals():
    def resolve_repo_dir(repo_name):
        cwd = Path.cwd()
        if (cwd / '.git').exists():
            return cwd
        nested = cwd / repo_name
        if (nested / '.git').exists():
            return nested
        return nested

if 'ensure_repo' not in globals():
    def ensure_repo(repo_dir, repo_name, branch):
        if (repo_dir / '.git').exists():
            status = subprocess.run(
                ['git', '-C', str(repo_dir), 'status', '--porcelain', '--untracked-files=no'],
                capture_output=True,
                text=True,
                check=True,
            )
            if status.stdout.strip():
                print(f'⚠️ Repo ready at {repo_dir}, but worktree is dirty. Skipping auto-pull for {branch}.')
            else:
                subprocess.run(['git', '-C', str(repo_dir), 'pull', 'origin', branch], check=True)
            return repo_dir
        token = os.environ.get('GITHUB_TOKEN')
        if not token:
            raise RuntimeError(
                'Repository checkout not found. Start Jupyter from the repo root, '
                'or set GITHUB_TOKEN before running this notebook.'
            )
        url = f'https://{token}@github.com/NA0XY/{repo_name}.git'
        subprocess.run(['git', 'clone', '-b', branch, url, str(repo_dir)], check=True)
        return repo_dir

REPO_DIR = ensure_repo(resolve_repo_dir(REPO_NAME), REPO_NAME, BRANCH)
os.chdir(str(REPO_DIR))
DATA_DIR = str(LOCAL_DATA)
print(f'📂 CWD:  {os.getcwd()}')
print(f'📂 LOCAL_DATA: {DATA_DIR}')
print(f'🏙️ TARGET_CITY: {TARGET_CITY}')


# ---
# ## Cell 5 · Master Pipeline Orchestrator

# In[ ]:


# ===========================================================
# Cell 5: Training & Experiment Engine
# Reads from LOCAL staged copy (REPO_DIR / 'local_stage' / 'data')
# ===========================================================
import subprocess, json, time, datetime, os, sys, shlex
from pathlib import Path
from IPython.display import display, update_display

try:
    from termcolor import colored
except ImportError:
    def colored(text, *args, **kwargs):
        return text

TARGET_CITY    = os.environ.get('TARGET_CITY', TARGET_CITY if 'TARGET_CITY' in globals() else 'bengaluru').lower()
if 'LOCAL_STAGE' not in globals() or 'LOCAL_DATA' not in globals():
    LOCAL_STAGE = REPO_DIR / 'local_stage'
    LOCAL_STAGE.mkdir(parents=True, exist_ok=True)
    LOCAL_DATA = LOCAL_STAGE / 'data'
LOCAL_DATA_DIR = str(LOCAL_DATA)
if 'VENV_DIR' not in globals():
    VENV_DIR = Path.cwd() / '.venvs' / 'urbanflow-training-server'
    VENV_BIN_DIR = VENV_DIR / ('Scripts' if os.name == 'nt' else 'bin')
    VENV_PYTHON = VENV_BIN_DIR / ('python.exe' if os.name == 'nt' else 'python')

if not VENV_PYTHON.exists():
    raise RuntimeError('Venv not found. Run Cell 2 first.')

STATE_FILE = Path(f'logs/run_state_training_{TARGET_CITY}.json')
STATE_FILE.parent.mkdir(parents=True, exist_ok=True)

completed = set()
if STATE_FILE.exists():
    with open(STATE_FILE) as f:
        completed = set(json.load(f).get('completed', []))
    print(f'📋 Resuming — {len(completed)} tasks already completed.')


class TrainingTask:
    def __init__(self, step, name, script, compute='🔴 GPU', force=False):
        self.step    = step
        self.name    = name
        self.script  = script
        self.compute = compute
        self.force   = force

    def execute(self):
        tag = self.compute
        step_log_path = REPO_DIR / 'logs' / 'training_steps' / f'step_{self.step:02d}.log'
        print(f"\n{colored(f'⚙️  [{tag}] Step {self.step}:', 'cyan', attrs=['bold'])} {self.name}")
        print(f"   {colored('🚀 RUNNING:', 'yellow')} {self.script}")
        print(f"   LOG: {step_log_path}")
        t0 = time.time()
        print_resource_snapshot(f'Pre-Task Snapshot: Step {self.step}')

        env = os.environ.copy()
        env['DATA_ROOT'] = LOCAL_DATA_DIR
        env['TARGET_CITY'] = TARGET_CITY
        env['PYTHONIOENCODING'] = 'utf-8'
        env['PYTHONUTF8'] = '1'

        rc, elapsed = run_streamed_command(
            [str(VENV_PYTHON), '-u', *shlex.split(self.script)],
            f'Training Step {self.step}',
            env=env,
            cwd=str(REPO_DIR) if 'REPO_DIR' in globals() else None,
            heartbeat_seconds=10,
            display_key=f'train_task_{self.step}',
            log_path=step_log_path,
        )
        print_resource_snapshot(f'Post-Task Snapshot: Step {self.step}')

        if rc == 0:
            print(f"   {colored('✅ SUCCESS', 'green')} ({elapsed:.0f}s)")
            completed.add(self.step)
            with open(STATE_FILE, 'w') as f:
                json.dump({'completed': list(completed),
                           'last_run': str(datetime.datetime.now())}, f)
            return True

        print(f"   {colored('❌ FAILED', 'red')} (code {rc}, {elapsed:.0f}s)")
        return False

C = TARGET_CITY
TRAINING_EXP_NAME = 'fast_run'
TRAINING_RESUME_DIR = LOCAL_DATA / 'experiments' / 'model_outputs' / 'openmeteo' / f'_resume_{C}_openmeteo_{TRAINING_EXP_NAME}'

#OLD PIPELINE 
# PIPELINE = [
#    TrainingTask(
#       step=55,
#        name='ST-GNN Training (Expanding Window CV)',
#        script=f'model_training/train_gnn.py --city {C} --source openmeteo --epochs 30 --log_every_batches 5',
#        force=True,
#    ),
#]
PIPELINE = [
    TrainingTask(
        step=55,
        name='ST-GNN Training (Expanding Window CV) - Fast Downsampled',
        script=f'model_training/train_gnn.py --city {C} --source openmeteo --epochs 30 --log_every_batches 5 --exp_name {TRAINING_EXP_NAME}',
        force=True,
    ),
]

print(colored('\n' + '='*55, 'blue', attrs=['bold']))
print(colored('  🚀 INITIATING URBANFLOW TRAINING PIPELINE 🚀  ', 'blue', attrs=['bold']))
print(colored('='*55 + '\n', 'blue', attrs=['bold']))
start_resource_monitor('Training Resource Monitor', refresh_seconds=5)
start_training_dashboard(lambda: TRAINING_RESUME_DIR, label='UrbanFlow Neural Flow', refresh_seconds=4)

try:
    for task in PIPELINE:
        ok = task.execute()
        if not ok:
            print(colored(f'\n⛔ Training halted at Step {task.step}.', 'red'))
            break
    else:
        print(colored('\n🎉 ALL TRAINING TASKS COMPLETE!', 'green', attrs=['bold']))
finally:
    stop_resource_monitor()
    stop_training_dashboard()


# ---
# ## Cell 6 · Sync Results Back: Local → Drive  🟢 CPU-Light
# After training completes, copy experiment artifacts
# back to Google Drive for persistent storage.

# In[ ]:


# ===========================================================
# Cell 6: Sync training results back to Drive via rclone
# Compute: 🟢 CPU-Light
# ===========================================================
import subprocess, time

sync_targets = [
    (LOCAL_DATA / 'experiments', 'gdrive:UrbanFlow_Data/data/experiments', 'experiment artifacts'),
    (LOCAL_DATA / 'hydrologic_components', 'gdrive:UrbanFlow_Data/data/hydrologic_components', 'hazard components'),
]

for local_path, remote_path, label in sync_targets:
    if not local_path.exists():
        print(f'ℹ️  No {label} to sync yet.')
        continue

    print(f'📤 Syncing {label}: {local_path} → {remote_path} …')
    print_resource_snapshot(f'Sync Start Snapshot: {label}')
    rc, elapsed = run_streamed_command(
        ['rclone', 'copy', '--progress', '--stats=10s', '--stats-one-line', str(local_path), remote_path],
        f'Sync {label}',
        cwd=str(REPO_DIR) if 'REPO_DIR' in globals() else None,
        heartbeat_seconds=12,
    )
    if rc != 0:
        raise RuntimeError(f'Failed to sync {label}.')
    print(f'✅ Synced {label}  ({elapsed:.0f}s)')
    print_resource_snapshot(f'Sync End Snapshot: {label}')

print('\n🎉 All results safely synced.')


# ---
# ## Cell 7 · Experiments (Phase 8)  🔴 GPU
# Run these **after** the full pipeline has completed.

# In[ ]:


# ===========================================================
# Cell 7: Experiment Suite  (Steps 62-65)
# Compute: 🔴 GPU
# ===========================================================
# Uncomment the experiment you want to run:

# !python experiments/run_experiments.py --city {TARGET_CITY} --experiment source_comparison --epochs 20
# !python experiments/run_experiments.py --city {TARGET_CITY} --experiment ablation --epochs 20
# !python experiments/run_experiments.py --city {TARGET_CITY} --experiment sensitivity --epochs 20
# !python experiments/run_experiments.py --city {TARGET_CITY} --experiment extreme_eval

print('💡 Uncomment an experiment line above and re-run this cell.')
print('   Remember to re-run Cell 6 afterwards to sync results back to Drive.')
