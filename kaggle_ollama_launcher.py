import os
import re
import json
import time
import shutil
import threading
import subprocess
from pathlib import Path
import customtkinter as ctk
from dotenv import load_dotenv, set_key

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

BASE_DIR = Path(__file__).parent.resolve()
ENV_PATH = BASE_DIR / ".env"
BUILD_DIR = BASE_DIR / "kaggle_kernel_build"
OUTPUT_DIR = BASE_DIR / "kaggle_output"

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


def gerar_codigo_notebook(modelo: str, contexto: int = 16384, kv_cache: str = "q8_0") -> dict:
    """Gera o Jupyter Notebook (.ipynb) otimizado para GPU T4 x2 do Kaggle."""
    script_python = f'''import os, re, json, time, shutil, subprocess, urllib.request

MODELO = "{modelo}"
CONTEXTO = {contexto}
KV_CACHE = "{kv_cache}"
OLLAMA_URL = "http://127.0.0.1:11434"
URL_RE = re.compile(r"https://[-a-z0-9]+\\.trycloudflare\\.com")

def log(msg):
    print(f"[{{time.strftime('%H:%M:%S')}}] {{msg}}", flush=True)

def sh(cmd):
    subprocess.run(cmd, shell=True, check=False)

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
ollama_proc = subprocess.Popen(["ollama", "serve"], env=env, stdout=open("/tmp/ollama.log", "w"), stderr=subprocess.STDOUT)

for _ in range(60):
    try:
        urllib.request.urlopen(OLLAMA_URL + "/api/tags", timeout=3)
        break
    except Exception:
        time.sleep(1)

log(f"3/5 Baixando modelo {{MODELO}}...")
sh(f"ollama pull {{MODELO}}")

log("4/5 Aquecendo modelo na VRAM...")
req = urllib.request.Request(
    OLLAMA_URL + "/api/generate",
    data=json.dumps({{"model": MODELO, "prompt": "ok", "stream": False, "options": {{"num_predict": 1}}}}).encode(),
    headers={{"Content-Type": "application/json"}},
)
urllib.request.urlopen(req, timeout=300)

log("5/5 Abrindo tunel Cloudflare...")
if not shutil.which("cloudflared"):
    sh("wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O /usr/local/bin/cloudflared && chmod +x /usr/local/bin/cloudflared")

cf_proc = subprocess.Popen(
    ["cloudflared", "tunnel", "--no-autoupdate", "--url", OLLAMA_URL, "--http-host-header", "localhost:11434"],
    stderr=subprocess.PIPE,
    stdout=subprocess.DEVNULL,
    text=True,
)

url_encontrada = None
t0 = time.time()
while time.time() - t0 < 60:
    linha = cf_proc.stderr.readline()
    if not linha:
        break
    m = URL_RE.search(linha)
    if m:
        url_encontrada = m.group(0)
        break

if url_encontrada:
    print("\\n" + "=" * 60, flush=True)
    print(f"CLOUD_URL_READY: {{url_encontrada}}", flush=True)
    print(f"OMNIROUTE_BASE_URL: {{url_encontrada}}/v1", flush=True)
    print("=" * 60 + "\\n", flush=True)
else:
    log("ERRO: Falha ao capturar URL do Cloudflare.")

while True:
    time.sleep(30)
    if cf_proc.poll() is not None:
        log("Tunel caiu, reiniciando...")
        cf_proc = subprocess.Popen(
            ["cloudflared", "tunnel", "--no-autoupdate", "--url", OLLAMA_URL, "--http-host-header", "localhost:11434"],
            stderr=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            text=True,
        )
        for _ in range(40):
            l = cf_proc.stderr.readline()
            m = URL_RE.search(l or "")
            if m:
                print(f"CLOUD_URL_READY: {{m.group(0)}}", flush=True)
                break
'''
    return {
        "cells": [
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [line + "\n" for line in script_python.splitlines()],
            }
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }


class KaggleOllamaApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("CyberVerse · Kaggle Cloud GPU Bridge (OmniRoute)")
        self.geometry("820x780")
        self.resizable(False, False)

        self.rodando = False
        self.url_atual = ""

        self._construir_ui()
        self._carregar_credenciais()
        self._atualizar_info_modelo("qwen3.8:27b")

    def _construir_ui(self):
        # Cabeçalho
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

        # 1. Frame de Credenciais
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
        self.entry_slug = ctk.CTkEntry(keys_frame, width=380, placeholder_text="omniroute-ollama-engine")
        self.entry_slug.grid(row=4, column=1, sticky="w", padx=10, pady=(4, 10))

        btn_salvar = ctk.CTkButton(
            keys_frame,
            text="Salvar Chaves",
            width=150,
            height=34,
            fg_color="#2b5b84",
            hover_color="#1e4260",
            command=self._salvar_credenciais,
        )
        btn_salvar.grid(row=1, column=2, rowspan=4, sticky="ns", padx=15, pady=10)

        # 2. Frame de Seleção de IA + Ficha Técnica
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

        self.btn_iniciar = ctk.CTkButton(
            top_ia,
            text="▶ Criar & Subir no Kaggle",
            width=210,
            height=36,
            font=ctk.CTkFont(weight="bold"),
            fg_color="#1f8b4c",
            hover_color="#166638",
            command=self._iniciar_thread,
        )
        self.btn_iniciar.pack(side="right")

        # Card de Pontos Fortes e Fracos
        card_info = ctk.CTkFrame(ia_frame, fg_color="#1a1d24", corner_radius=8)
        card_info.pack(fill="x", padx=15, pady=(4, 12))

        self.lbl_meta = ctk.CTkLabel(
            card_info,
            text="",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#60a5fa",
            anchor="w",
        )
        self.lbl_meta.pack(fill="x", padx=12, pady=(8, 2))

        self.lbl_fortes = ctk.CTkLabel(
            card_info,
            text="",
            font=ctk.CTkFont(size=12),
            text_color="#4ade80",
            wraplength=730,
            justify="left",
            anchor="w",
        )
        self.lbl_fortes.pack(fill="x", padx=12, pady=2)

        self.lbl_fracos = ctk.CTkLabel(
            card_info,
            text="",
            font=ctk.CTkFont(size=12),
            text_color="#f87171",
            wraplength=730,
            justify="left",
            anchor="w",
        )
        self.lbl_fracos.pack(fill="x", padx=12, pady=(2, 8))

        # 3. Frame de Resultado (Link Cloud)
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

        self.btn_copiar = ctk.CTkButton(url_row, text="Copiar URL", width=120, command=self._copiar_url)
        self.btn_copiar.pack(side="right")

        # Console de Logs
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

    def log(self, texto: str):
        ts = time.strftime("%H:%M:%S")
        self.textbox_log.insert("end", f"[{ts}] {texto}\n")
        self.textbox_log.see("end")

    def _carregar_credenciais(self):
        self.entry_user.insert(0, os.getenv("KAGGLE_USERNAME", ""))
        self.entry_key.insert(0, os.getenv("KAGGLE_KEY", ""))
        self.entry_hf.insert(0, os.getenv("HF_TOKEN", ""))
        self.entry_slug.insert(0, os.getenv("KAGGLE_SLUG", "omniroute-ollama-engine"))

    def _salvar_credenciais(self):
        user = self.entry_user.get().strip()
        key = self.entry_key.get().strip()
        hf = self.entry_hf.get().strip()
        slug = re.sub(r"[^a-z0-9-]", "-", self.entry_slug.get().strip().lower()) or "omniroute-ollama-engine"

        if not ENV_PATH.exists():
            ENV_PATH.touch()

        set_key(str(ENV_PATH), "KAGGLE_USERNAME", user)
        set_key(str(ENV_PATH), "KAGGLE_KEY", key)
        set_key(str(ENV_PATH), "HF_TOKEN", hf)
        set_key(str(ENV_PATH), "KAGGLE_SLUG", slug)

        os.environ["KAGGLE_USERNAME"] = user
        os.environ["KAGGLE_KEY"] = key
        self.log("Chaves salvas em .env com sucesso.")

    def _copiar_url(self):
        url = self.entry_url.get().strip()
        if url:
            self.clipboard_clear()
            self.clipboard_append(url)
            self.log(f"Copiado para a área de transferência: {url}")

    def _iniciar_thread(self):
        if self.rodando:
            return
        self._salvar_credenciais()
        user = self.entry_user.get().strip()
        key = self.entry_key.get().strip()
        if not user or not key:
            self.log("ERRO: Preencha KAGGLE_USERNAME e KAGGLE_KEY antes de iniciar.")
            return

        self.rodando = True
        self.btn_iniciar.configure(state="disabled", text="Executando no Kaggle...")
        threading.Thread(target=self._fluxo_kaggle, daemon=True).start()

    def _fluxo_kaggle(self):
        try:
            user = os.environ["KAGGLE_USERNAME"]
            slug = os.environ["KAGGLE_SLUG"]
            kernel_id = f"{user}/{slug}"
            modelo = self.combo_modelo.get().strip()

            if BUILD_DIR.exists():
                shutil.rmtree(BUILD_DIR)
            BUILD_DIR.mkdir(parents=True)

            nb_path = BUILD_DIR / f"{slug}.ipynb"
            meta_path = BUILD_DIR / "kernel-metadata.json"

            with open(nb_path, "w", encoding="utf-8") as f:
                json.dump(gerar_codigo_notebook(modelo), f, indent=2)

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

            self.log(f"Enviando notebook '{kernel_id}' com modelo '{modelo}' para o Kaggle...")
            res_push = subprocess.run(
                ["kaggle", "kernels", "push", "-p", str(BUILD_DIR)],
                capture_output=True,
                text=True,
            )
            if res_push.returncode != 0:
                self.log(f"Falha no push: {res_push.stderr or res_push.stdout}")
                return

            self.log(res_push.stdout.strip())
            self.log("Aguardando container iniciar e baixar o modelo...")

            url_encontrada = None
            for tentativa in range(1, 90):
                time.sleep(10)
                status_proc = subprocess.run(
                    ["kaggle", "kernels", "status", kernel_id],
                    capture_output=True,
                    text=True,
                )
                status_txt = (status_proc.stdout or "").strip()
                self.log(f"[{tentativa}] Status: {status_txt}")

                if "error" in status_txt.lower():
                    self.log("O kernel falhou no Kaggle. Verifique se sua conta tem telefone verificado para GPU/Internet.")
                    break

                OUTPUT_DIR.mkdir(exist_ok=True)
                subprocess.run(
                    ["kaggle", "kernels", "output", kernel_id, "-p", str(OUTPUT_DIR)],
                    capture_output=True,
                    text=True,
                )

                for arquivo in OUTPUT_DIR.glob("*"):
                    if arquivo.is_file():
                        conteudo = arquivo.read_text(encoding="utf-8", errors="ignore")
                        m = re.search(r"CLOUD_URL_READY:\s*(https://[-a-z0-9]+\.trycloudflare\.com)", conteudo)
                        if m:
                            url_encontrada = m.group(1) + "/v1"
                            break

                if url_encontrada:
                    self.url_atual = url_encontrada
                    self.entry_url.delete(0, "end")
                    self.entry_url.insert(0, url_encontrada)
                    self.log(f"SUCESSO! Endpoint pronto: {url_encontrada}")
                    break

        except Exception as e:
            self.log(f"Erro inesperado: {e}")
        finally:
            self.rodando = False
            self.btn_iniciar.configure(state="normal", text="▶ Criar & Subir no Kaggle")


if __name__ == "__main__":
    app = KaggleOllamaApp()
    app.mainloop()