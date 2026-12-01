import os
import re
import json
import time
import queue
import shutil
import secrets
import threading
import subprocess
import urllib.request
from pathlib import Path
import customtkinter as ctk
from dotenv import load_dotenv, set_key

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

BASE_DIR = Path(__file__).parent.resolve()
ENV_PATH = BASE_DIR / ".env"
BUILD_DIR = BASE_DIR / "kaggle_kernel_build"
OUTPUT_DIR = BASE_DIR / "kaggle_output"

SLUG_PADRAO = "omniroute-ollama-engine"
OPCOES_CONTEXTO = ["8192", "16384", "32768", "65536"]
OPCOES_KV = ["q8_0", "f16", "q4_0"]

load_dotenv(ENV_PATH)

# Catálogo detalhado calibrado para a GPU dupla T4 x2 do Kaggle (30 GB VRAM combinados)
CATALOGO_MODELOS = {
    "qwen3.8:27b": {
        "vram": "~18 GB VRAM (Cabe com folga na T4 x2)",
        "perfil": "Chat Geral, Raciocínio e Agentes",
        "fortes": "Excelente qualidade geral, contexto de 256K, suporte nativo a tool-calling e ótimo português.",
        "fracos": "Mais pesado que modelos 14B; resposta inicial um pouco mais lenta se o contexto estiver cheio.",
    },
    "qwen3-coder:30b": {
        "vram": "~19 GB VRAM (MoE com 3.3B ativos)",
        "perfil": "Programação, Refatoração e Scripts",
        "fortes": "Arquitetura Mixture-of-Experts ultrarrápida na geração de código, 256K de contexto e altíssima precisão técnica.",
        "fracos": "Focado em código e lógica; menos criativo para escrita literária ou roleplay livre.",
    },
    "devstral-small-2": {
        "vram": "~15 GB VRAM (24B denso)",
        "perfil": "Agentes de Código (Cline, Cursor, OpenClaw)",
        "fortes": "Especializado em engenharia de software autônoma, edição multi-arquivo e uso de ferramentas (384K contexto).",
        "fracos": "Consome quase metade da VRAM da T4 x2; não é voltado para conversação casual.",
    },
    "gemma4:26b": {
        "vram": "~18 GB VRAM",
        "perfil": "Multimodal (Visão + Texto) e Raciocínio",
        "fortes": "Respostas muito nítidas, entende imagens/prints nativamente e possui janela de 256K.",
        "fracos": "Algumas ferramentas antigas de agentes exigem ajuste fino no template de prompt.",
    },
    "gemma4:12b": {
        "vram": "~8 GB VRAM",
        "perfil": "Uso Geral Rápido + Visão",
        "fortes": "Muito leve e rápido na T4, excelente custo-benefício entre velocidade e inteligência.",
        "fracos": "Inferior às versões 26B/27B em tarefas de raciocínio lógico complexo.",
    },
    "deepseek-r1:14b": {
        "vram": "~10 GB VRAM",
        "perfil": "Raciocínio Profundo, Matemática e Debug Difícil",
        "fortes": "Pensa passo a passo (<think>) antes de responder, evitando erros bobos em lógica e arquitetura.",
        "fracos": "Gasta 2x a 5x mais tokens por causa do pensamento interno, tornando a resposta mais demorada.",
    },
    "deepseek-r1:32b": {
        "vram": "~20 GB VRAM",
        "perfil": "Raciocínio Pesado de Alto Nível",
        "fortes": "Qualidade próxima a modelos frontier fechados para análise crítica, código complexo e planejamento.",
        "fracos": "Alto consumo de VRAM e latência maior devido à cadeia de pensamento extensa.",
    },
    "gpt-oss:20b": {
        "vram": "~13 GB VRAM (Quantização MXFP4)",
        "perfil": "Uso Geral Versátil (OpenAI Open-Weight)",
        "fortes": "Permite ajustar esforço de raciocínio (baixo/médio/alto), rápido e muito equilibrado.",
        "fracos": "Em modo de raciocínio alto aumenta a latência; exige suporte atualizado do Ollama.",
    },
    "mistral-small3.2:24b": {
        "vram": "~15 GB VRAM",
        "perfil": "Chat Multimodal e Function Calling",
        "fortes": "Muito confiável em chamadas de API/ferramentas (JSON estruturado) e baixa taxa de alucinação.",
        "fracos": "Menor janela de contexto comparado à família Qwen 3.",
    },
    "qwen2.5-coder:14b": {
        "vram": "~9 GB VRAM",
        "perfil": "Código Rápido e Baixa Latência",
        "fortes": "Extremamente rápido na T4, ótimo para autocomplete e scripts Python/JS sem engasgos.",
        "fracos": "Contexto menor (32K) que o qwen3-coder:30b.",
    },
    "hermes3:8b": {
        "vram": "~6 GB VRAM",
        "perfil": "Agentes, Roleplay e Obediência a System Prompt",
        "fortes": "Segue instruções de sistema complexas à risca sem recusas desnecessárias; muito leve.",
        "fracos": "Capacidade limitada em matemática avançada ou bases de código muito grandes.",
    },
    "huihui_ai/qwen2.5-abliterate:14b": {
        "vram": "~10 GB VRAM",
        "perfil": "Sem Censura (Abliterado) - Equilibrado",
        "fortes": "Remove recusas de segurança mantendo boa inteligência geral e velocidade na T4.",
        "fracos": "Pode ser menos preciso em tarefas estritas de programação que os modelos base mais novos.",
    },
    "huihui_ai/qwen2.5-abliterate:32b": {
        "vram": "~22 GB VRAM",
        "perfil": "Sem Censura (Abliterado) - Alta Capacidade",
        "fortes": "Alta coerência narrativa, escrita criativa sem filtros e ótimo entendimento de contexto longo.",
        "fracos": "Ocupa quase toda a memória da T4 x2; exige cache KV quantizado (q8_0).",
    },
    "huihui_ai/qwen3.6-abliterated:27b": {
        "vram": "~19 GB VRAM",
        "perfil": "Sem Censura (Abliterado) - Nova Geração",
        "fortes": "Combina a arquitetura moderna do Qwen 3.6 com remoção de filtros; excelente para agentes sem restrições.",
        "fracos": "Modelo de comunidade; pode demorar um pouco mais no download inicial no Kaggle.",
    },
    "llama3.1:8b": {
        "vram": "~6 GB VRAM",
        "perfil": "Compatibilidade Universal e Velocidade Máxima",
        "fortes": "Padrão da indústria: funciona com 100% dos plugins, frameworks e templates sem ajustes.",
        "fracos": "Geração anterior; superado em raciocínio e português pelos modelos Qwen 3 e Gemma 4.",
    },
}


# Template do notebook. Placeholders __X__ são substituídos depois (evita o inferno de {{chaves}} do f-string).
NOTEBOOK_TEMPLATE = r'''import os, re, json, time, shutil, subprocess, sys, urllib.request

MODELO = "__MODELO__"
CONTEXTO = __CONTEXTO__
KV_CACHE = "__KV__"
HF_TOKEN = "__HF__"
NTFY_TOPIC = "__TOPIC__"
OLLAMA_URL = "http://127.0.0.1:11434"
URL_RE = re.compile(r"https://[-a-z0-9]+\.trycloudflare\.com")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sh(cmd):
    return subprocess.run(cmd, shell=True, check=False).returncode


def anunciar(url):
    """Imprime a URL no log e envia para o ntfy (o app local lê de lá enquanto o notebook roda)."""
    print("=" * 60, flush=True)
    print(f"CLOUD_URL_READY: {url}", flush=True)
    print(f"OMNIROUTE_BASE_URL: {url}/v1", flush=True)
    print("=" * 60, flush=True)
    if NTFY_TOPIC:
        try:
            req = urllib.request.Request(
                f"https://ntfy.sh/{NTFY_TOPIC}",
                data=f"CLOUD_URL_READY: {url}".encode(),
                method="POST",
            )
            urllib.request.urlopen(req, timeout=15)
        except Exception as e:
            log(f"Aviso: não consegui notificar o app via ntfy ({e}).")


def abrir_tunel():
    proc = subprocess.Popen(
        ["cloudflared", "tunnel", "--no-autoupdate", "--url", OLLAMA_URL, "--http-host-header", "localhost:11434"],
        stderr=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        text=True,
    )
    t0 = time.time()
    while time.time() - t0 < 60:
        linha = proc.stderr.readline()
        if not linha:
            break
        m = URL_RE.search(linha)
        if m:
            return proc, m.group(0)
    return proc, None


log("1/5 Instalando dependencias e Ollama...")
sh("apt-get -qq update && apt-get -qq install -y zstd pciutils lshw")
if not shutil.which("ollama"):
    sh("curl -fsSL https://ollama.com/install.sh | sh")

log("2/5 Iniciando servidor Ollama nas GPUs...")
env = dict(
    os.environ,
    OLLAMA_HOST="127.0.0.1:11434",
    OLLAMA_ORIGINS="*",
    OLLAMA_KEEP_ALIVE="12h",
    OLLAMA_NUM_PARALLEL="2",
    OLLAMA_FLASH_ATTENTION="1",
    OLLAMA_KV_CACHE_TYPE=KV_CACHE,
    OLLAMA_CONTEXT_LENGTH=str(CONTEXTO),
)
if HF_TOKEN:
    env["HF_TOKEN"] = HF_TOKEN
ollama_proc = subprocess.Popen(
    ["ollama", "serve"], env=env, stdout=open("/tmp/ollama.log", "w"), stderr=subprocess.STDOUT
)

pronto = False
for _ in range(60):
    try:
        urllib.request.urlopen(OLLAMA_URL + "/api/tags", timeout=3)
        pronto = True
        break
    except Exception:
        time.sleep(1)
if not pronto:
    log("ERRO: servidor Ollama não subiu. Últimas linhas do log:")
    sh("tail -n 30 /tmp/ollama.log")
    sys.exit(1)

log(f"3/5 Baixando modelo {MODELO}...")
if sh(f"ollama pull {MODELO}") != 0:
    log(f"ERRO: 'ollama pull {MODELO}' falhou. Confira se a tag existe em ollama.com/library.")
    sys.exit(1)

log("4/5 Aquecendo modelo na VRAM...")
req = urllib.request.Request(
    OLLAMA_URL + "/api/generate",
    data=json.dumps({"model": MODELO, "prompt": "ok", "stream": False, "options": {"num_predict": 1}}).encode(),
    headers={"Content-Type": "application/json"},
)
urllib.request.urlopen(req, timeout=600)

log("5/5 Abrindo tunel Cloudflare...")
if not shutil.which("cloudflared"):
    sh("wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O /usr/local/bin/cloudflared && chmod +x /usr/local/bin/cloudflared")

cf_proc, url = abrir_tunel()
if url:
    anunciar(url)
else:
    log("ERRO: Falha ao capturar URL do Cloudflare.")

while True:
    time.sleep(30)
    if cf_proc.poll() is not None:
        log("Tunel caiu, reiniciando...")
        cf_proc, url = abrir_tunel()
        if url:
            anunciar(url)
'''


def gerar_codigo_notebook(modelo: str, contexto: int = 16384, kv_cache: str = "q8_0",
                          hf_token: str = "", ntfy_topic: str = "") -> dict:
    """Gera o Jupyter Notebook (.ipynb) otimizado para GPU T4 x2 do Kaggle."""
    script = (
        NOTEBOOK_TEMPLATE
        .replace("__MODELO__", modelo)
        .replace("__CONTEXTO__", str(int(contexto)))
        .replace("__KV__", kv_cache)
        .replace("__HF__", hf_token)
        .replace("__TOPIC__", ntfy_topic)
    )
    return {
        "cells": [
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": script.splitlines(keepends=True),
            }
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }


def limpar_slug(texto: str) -> str:
    slug = re.sub(r"[^a-z0-9-]+", "-", texto.strip().lower()).strip("-")
    return slug or SLUG_PADRAO


class KaggleOllamaApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("CyberVerse · Kaggle Cloud GPU Bridge (OmniRoute)")
        self.geometry("820x860")
        self.resizable(False, False)

        self.rodando = False
        self.url_atual = ""
        self.parar_evento = threading.Event()
        self.fila_ui = queue.Queue()  # tudo que a thread de fundo quer mostrar passa por aqui

        self._construir_ui()
        self._carregar_credenciais()
        self._atualizar_info_modelo("qwen3.8:27b")
        self.after(100, self._drenar_fila)

    # ------------------------------------------------------------------ UI
    def _construir_ui(self):
        header = ctk.CTkFrame(self, fg_color="transparent")
        header.pack(fill="x", padx=20, pady=(16, 8))
        ctk.CTkLabel(
            header,
            text="Kaggle GPU → OmniRoute Launcher",
            font=ctk.CTkFont(size=22, weight="bold"),
        ).pack(anchor="w")
        ctk.CTkLabel(
            header,
            text="Configure suas chaves, compare os pontos fortes/fracos da IA e suba o motor na nuvem.",
            text_color="gray70",
        ).pack(anchor="w")

        # 1. Credenciais
        keys_frame = ctk.CTkFrame(self)
        keys_frame.pack(fill="x", padx=20, pady=6)

        ctk.CTkLabel(
            keys_frame,
            text="1. Credenciais & Chaves (salvas em .env)",
            font=ctk.CTkFont(size=14, weight="bold"),
        ).grid(row=0, column=0, columnspan=3, sticky="w", padx=15, pady=(10, 6))

        ctk.CTkLabel(keys_frame, text="Kaggle Username:").grid(row=1, column=0, sticky="w", padx=15, pady=4)
        self.entry_user = ctk.CTkEntry(keys_frame, width=380, placeholder_text="seu_usuario_kaggle")
        self.entry_user.grid(row=1, column=1, sticky="w", padx=10, pady=4)

        ctk.CTkLabel(keys_frame, text="Kaggle API Key:").grid(row=2, column=0, sticky="w", padx=15, pady=4)
        self.entry_key = ctk.CTkEntry(keys_frame, width=380, show="*", placeholder_text="xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx")
        self.entry_key.grid(row=2, column=1, sticky="w", padx=10, pady=4)

        ctk.CTkLabel(keys_frame, text="HF Token (Opcional):").grid(row=3, column=0, sticky="w", padx=15, pady=4)
        self.entry_hf = ctk.CTkEntry(keys_frame, width=380, show="*", placeholder_text="hf_...")
        self.entry_hf.grid(row=3, column=1, sticky="w", padx=10, pady=4)

        ctk.CTkLabel(keys_frame, text="Slug do Notebook:").grid(row=4, column=0, sticky="w", padx=15, pady=(4, 10))
        self.entry_slug = ctk.CTkEntry(keys_frame, width=380, placeholder_text=SLUG_PADRAO)
        self.entry_slug.grid(row=4, column=1, sticky="w", padx=10, pady=(4, 10))

        ctk.CTkButton(
            keys_frame,
            text="Salvar Chaves",
            width=150,
            height=34,
            fg_color="#2b5b84",
            hover_color="#1e4260",
            command=self._salvar_credenciais,
        ).grid(row=1, column=2, rowspan=4, sticky="ns", padx=15, pady=10)

        # 2. Modelo + ficha técnica
        ia_frame = ctk.CTkFrame(self)
        ia_frame.pack(fill="x", padx=20, pady=6)

        top_ia = ctk.CTkFrame(ia_frame, fg_color="transparent")
        top_ia.pack(fill="x", padx=15, pady=(10, 6))

        ctk.CTkLabel(
            top_ia,
            text="2. Selecione o Modelo de IA:",
            font=ctk.CTkFont(size=14, weight="bold"),
        ).pack(side="left")

        self.combo_modelo = ctk.CTkComboBox(
            top_ia,
            values=list(CATALOGO_MODELOS.keys()),
            width=310,
            command=self._atualizar_info_modelo,
        )
        self.combo_modelo.set("qwen3.8:27b")
        self.combo_modelo.pack(side="left", padx=12)

        # Opções de contexto / cache KV (antes eram fixas no código)
        opts = ctk.CTkFrame(ia_frame, fg_color="transparent")
        opts.pack(fill="x", padx=15, pady=(0, 6))

        ctk.CTkLabel(opts, text="Contexto (tokens):").pack(side="left")
        self.combo_ctx = ctk.CTkComboBox(opts, values=OPCOES_CONTEXTO, width=110)
        self.combo_ctx.set("16384")
        self.combo_ctx.pack(side="left", padx=(8, 20))

        ctk.CTkLabel(opts, text="Cache KV:").pack(side="left")
        self.combo_kv = ctk.CTkComboBox(opts, values=OPCOES_KV, width=100, state="readonly")
        self.combo_kv.set("q8_0")
        self.combo_kv.pack(side="left", padx=8)

        # Card de pontos fortes e fracos
        card_info = ctk.CTkFrame(ia_frame, fg_color="#1a1d24", corner_radius=8)
        card_info.pack(fill="x", padx=15, pady=(4, 12))

        self.lbl_meta = ctk.CTkLabel(
            card_info, text="", font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#60a5fa", anchor="w",
        )
        self.lbl_meta.pack(fill="x", padx=12, pady=(8, 2))

        self.lbl_fortes = ctk.CTkLabel(
            card_info, text="", font=ctk.CTkFont(size=12), text_color="#4ade80",
            wraplength=730, justify="left", anchor="w",
        )
        self.lbl_fortes.pack(fill="x", padx=12, pady=2)

        self.lbl_fracos = ctk.CTkLabel(
            card_info, text="", font=ctk.CTkFont(size=12), text_color="#f87171",
            wraplength=730, justify="left", anchor="w",
        )
        self.lbl_fracos.pack(fill="x", padx=12, pady=(2, 8))

        # Botões de ação
        acoes = ctk.CTkFrame(self, fg_color="transparent")
        acoes.pack(fill="x", padx=20, pady=6)

        self.btn_iniciar = ctk.CTkButton(
            acoes,
            text="▶ Criar & Subir no Kaggle",
            height=38,
            font=ctk.CTkFont(weight="bold"),
            fg_color="#1f8b4c",
            hover_color="#166638",
            command=self._iniciar_thread,
        )
        self.btn_iniciar.pack(side="left", fill="x", expand=True, padx=(0, 8))

        self.btn_parar = ctk.CTkButton(
            acoes,
            text="■ Parar monitoramento",
            height=38,
            width=190,
            fg_color="#8b1f1f",
            hover_color="#661616",
            state="disabled",
            command=self._parar,
        )
        self.btn_parar.pack(side="right")

        # 3. Resultado
        res_frame = ctk.CTkFrame(self)
        res_frame.pack(fill="x", padx=20, pady=6)

        ctk.CTkLabel(
            res_frame,
            text="3. Base URL para o OmniRoute (/v1):",
            font=ctk.CTkFont(size=14, weight="bold"),
        ).pack(anchor="w", padx=15, pady=(10, 4))

        url_row = ctk.CTkFrame(res_frame, fg_color="transparent")
        url_row.pack(fill="x", padx=15, pady=(0, 12))

        self.entry_url = ctk.CTkEntry(
            url_row,
            placeholder_text="Aguardando túnel do Kaggle...",
            font=ctk.CTkFont(family="Consolas", size=13),
        )
        self.entry_url.pack(side="left", fill="x", expand=True, padx=(0, 10))

        ctk.CTkButton(url_row, text="Copiar URL", width=120, command=self._copiar_url).pack(side="right")

        # Console de logs
        self.textbox_log = ctk.CTkTextbox(self, height=160, font=ctk.CTkFont(family="Consolas", size=12))
        self.textbox_log.pack(fill="both", expand=True, padx=20, pady=(6, 16))
        self.log("Pronto. Escolha o modelo acima para ver os pontos fortes/fracos e clique em 'Criar & Subir no Kaggle'.")

    def _atualizar_info_modelo(self, escolha: str):
        info = CATALOGO_MODELOS.get(escolha.strip())
        if info:
            self.lbl_meta.configure(text=f"⚡ Perfil: {info['perfil']}   |   💾 Consumo: {info['vram']}")
            self.lbl_fortes.configure(text=f"✅ Pontos Fortes: {info['fortes']}")
            self.lbl_fracos.configure(text=f"⚠️ Pontos Fracos: {info['fracos']}")
        else:
            self.lbl_meta.configure(text=f"⚡ Modelo customizado: {escolha}")
            self.lbl_fortes.configure(text="✅ Pontos Fortes: Tag personalizada informada manualmente pelo usuário.")
            self.lbl_fracos.configure(text="⚠️ Pontos Fracos: Verifique se o tamanho cabe nos 30 GB de VRAM da T4 x2.")

    # ------------------------------------------------- thread-safety da UI
    def ui(self, fn):
        """Agenda uma função para rodar na thread principal (segura para chamar de qualquer thread)."""
        self.fila_ui.put(fn)

    def _drenar_fila(self):
        try:
            while True:
                self.fila_ui.get_nowait()()
        except queue.Empty:
            pass
        self.after(100, self._drenar_fila)

    def log(self, texto: str):
        ts = time.strftime("%H:%M:%S")
        linha = f"[{ts}] {texto}\n"

        def _escrever():
            self.textbox_log.insert("end", linha)
            self.textbox_log.see("end")

        self.ui(_escrever)

    # ------------------------------------------------------ credenciais/.env
    def _carregar_credenciais(self):
        self.entry_user.insert(0, os.getenv("KAGGLE_USERNAME", ""))
        self.entry_key.insert(0, os.getenv("KAGGLE_KEY", ""))
        self.entry_hf.insert(0, os.getenv("HF_TOKEN", ""))
        self.entry_slug.insert(0, os.getenv("KAGGLE_SLUG", SLUG_PADRAO))

    def _salvar_credenciais(self) -> dict:
        """Salva no .env E em os.environ, e devolve a configuração.

        O erro 'KAGGLE_SLUG' acontecia porque o slug era gravado no .env mas nunca
        colocado em os.environ, e o fluxo depois lia os.environ["KAGGLE_SLUG"].
        """
        cfg = {
            "KAGGLE_USERNAME": self.entry_user.get().strip(),
            "KAGGLE_KEY": self.entry_key.get().strip(),
            "HF_TOKEN": self.entry_hf.get().strip(),
            "KAGGLE_SLUG": limpar_slug(self.entry_slug.get()),
        }
        # Tópico privado usado para receber a URL do túnel enquanto o notebook roda
        cfg["NTFY_TOPIC"] = os.getenv("NTFY_TOPIC") or f"omniroute-{secrets.token_urlsafe(16)}"

        if not ENV_PATH.exists():
            ENV_PATH.touch()
        for chave, valor in cfg.items():
            set_key(str(ENV_PATH), chave, valor)
            os.environ[chave] = valor

        # Mostra na tela o slug já normalizado
        self.entry_slug.delete(0, "end")
        self.entry_slug.insert(0, cfg["KAGGLE_SLUG"])

        self.log("Chaves salvas em .env com sucesso.")
        return cfg

    def _copiar_url(self):
        url = self.entry_url.get().strip()
        if url:
            self.clipboard_clear()
            self.clipboard_append(url)
            self.log(f"Copiado para a área de transferência: {url}")

    # ------------------------------------------------------------- execução
    def _iniciar_thread(self):
        if self.rodando:
            return

        cfg = self._salvar_credenciais()
        if not cfg["KAGGLE_USERNAME"] or not cfg["KAGGLE_KEY"]:
            self.log("ERRO: Preencha KAGGLE_USERNAME e KAGGLE_KEY antes de iniciar.")
            return
        if not shutil.which("kaggle"):
            self.log("ERRO: comando 'kaggle' não encontrado. Instale com: pip install kaggle")
            return

        # Lê TUDO da UI aqui, na thread principal; a thread de fundo nunca toca em widgets.
        try:
            contexto = int(self.combo_ctx.get().strip())
        except ValueError:
            self.log("ERRO: contexto inválido, use um número (ex: 16384).")
            return
        cfg.update(
            modelo=self.combo_modelo.get().strip(),
            contexto=contexto,
            kv_cache=self.combo_kv.get().strip(),
        )
        if not cfg["modelo"]:
            self.log("ERRO: escolha ou digite um modelo.")
            return

        self.rodando = True
        self.parar_evento.clear()
        self.btn_iniciar.configure(state="disabled", text="Executando no Kaggle...")
        self.btn_parar.configure(state="normal")
        threading.Thread(target=self._fluxo_kaggle, args=(cfg,), daemon=True).start()

    def _parar(self):
        self.parar_evento.set()
        self.log("Monitoramento interrompido. (O notebook continua no Kaggle até você pará-lo lá.)")

    def _kaggle(self, cfg: dict, *args):
        env = dict(os.environ, KAGGLE_USERNAME=cfg["KAGGLE_USERNAME"], KAGGLE_KEY=cfg["KAGGLE_KEY"])
        return subprocess.run(["kaggle", *args], capture_output=True, text=True, env=env)

    def _ler_ntfy(self, topic: str, desde: int):
        """Consulta o ntfy por mensagens novas com a URL do túnel."""
        try:
            url = f"https://ntfy.sh/{topic}/json?poll=1&since={desde}"
            with urllib.request.urlopen(url, timeout=15) as resp:
                achada = None
                for linha in resp.read().decode("utf-8", errors="ignore").splitlines():
                    try:
                        msg = json.loads(linha)
                    except json.JSONDecodeError:
                        continue
                    m = re.search(r"https://[-a-z0-9]+\.trycloudflare\.com", msg.get("message", ""))
                    if msg.get("event") == "message" and m:
                        achada = m.group(0)  # fica com a mais recente
                return achada
        except Exception:
            return None

    def _ler_output_kaggle(self, cfg: dict, kernel_id: str):
        """Fallback: baixa o output do kernel (só costuma existir depois que a sessão termina)."""
        OUTPUT_DIR.mkdir(exist_ok=True)
        self._kaggle(cfg, "kernels", "output", kernel_id, "-p", str(OUTPUT_DIR))
        for arquivo in OUTPUT_DIR.glob("*"):
            if arquivo.is_file():
                conteudo = arquivo.read_text(encoding="utf-8", errors="ignore")
                m = re.search(r"CLOUD_URL_READY:\s*(https://[-a-z0-9]+\.trycloudflare\.com)", conteudo)
                if m:
                    return m.group(1)
        return None

    def _mostrar_url(self, base: str):
        url = base + "/v1"
        self.url_atual = url

        def _atualizar():
            self.entry_url.delete(0, "end")
            self.entry_url.insert(0, url)

        self.ui(_atualizar)
        self.log(f"SUCESSO! Endpoint pronto: {url}")

    def _fluxo_kaggle(self, cfg: dict):
        try:
            user = cfg["KAGGLE_USERNAME"]
            slug = cfg["KAGGLE_SLUG"]
            modelo = cfg["modelo"]
            kernel_id = f"{user}/{slug}"

            if BUILD_DIR.exists():
                shutil.rmtree(BUILD_DIR)
            BUILD_DIR.mkdir(parents=True)

            nb_path = BUILD_DIR / f"{slug}.ipynb"
            meta_path = BUILD_DIR / "kernel-metadata.json"

            notebook = gerar_codigo_notebook(
                modelo,
                contexto=cfg["contexto"],
                kv_cache=cfg["kv_cache"],
                hf_token=cfg["HF_TOKEN"],
                ntfy_topic=cfg["NTFY_TOPIC"],
            )
            with open(nb_path, "w", encoding="utf-8") as f:
                json.dump(notebook, f, indent=2)

            metadata = {
                "id": kernel_id,
                "title": slug,
                "code_file": f"{slug}.ipynb",
                "language": "python",
                "kernel_type": "notebook",
                "is_private": "true",
                "enable_gpu": "true",
                "enable_tpu": "false",
                "enable_internet": "true",
                "dataset_sources": [],
                "competition_sources": [],
                "kernel_sources": [],
                "model_sources": [],
            }
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(metadata, f, indent=2)

            self.log(f"Enviando notebook '{kernel_id}' com modelo '{modelo}' "
                     f"(ctx {cfg['contexto']}, KV {cfg['kv_cache']}) para o Kaggle...")
            desde = int(time.time())
            res_push = self._kaggle(cfg, "kernels", "push", "-p", str(BUILD_DIR))
            if res_push.returncode != 0:
                self.log(f"Falha no push: {res_push.stderr or res_push.stdout}")
                return

            self.log((res_push.stdout or "").strip())
            self.log("Aguardando container iniciar e baixar o modelo...")

            for tentativa in range(1, 180):  # ~30 min
                if self.parar_evento.wait(10):
                    return

                status_proc = self._kaggle(cfg, "kernels", "status", kernel_id)
                status_txt = (status_proc.stdout or status_proc.stderr or "").strip()
                self.log(f"[{tentativa}] Status: {status_txt}")
                baixo = status_txt.lower()

                base = self._ler_ntfy(cfg["NTFY_TOPIC"], desde)
                if not base and ("complete" in baixo or "error" in baixo or "cancel" in baixo):
                    base = self._ler_output_kaggle(cfg, kernel_id)

                if base:
                    self._mostrar_url(base)
                    return

                if "error" in baixo or "cancel" in baixo:
                    self.log("O kernel falhou no Kaggle. Verifique se sua conta tem telefone verificado "
                             "para GPU/Internet e se a tag do modelo existe no Ollama.")
                    return
                if "complete" in baixo:
                    self.log("O kernel terminou sem gerar URL. Abra o notebook no Kaggle e veja o log.")
                    return

            self.log("Tempo esgotado esperando o túnel. Veja o notebook direto no Kaggle.")

        except Exception as e:
            self.log(f"Erro inesperado: {type(e).__name__}: {e}")
        finally:
            def _restaurar():
                self.rodando = False
                self.btn_iniciar.configure(state="normal", text="▶ Criar & Subir no Kaggle")
                self.btn_parar.configure(state="disabled")

            self.ui(_restaurar)


if __name__ == "__main__":
    app = KaggleOllamaApp()
    app.mainloop()