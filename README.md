# Echo — transcritor de áudio de sistema (Windows)

MVP desktop que captura o que o **Windows está reproduzindo** (WASAPI loopback via **PyAudioWPatch**), reamostra para **16 kHz mono** e transcreve **localmente** com `faster-whisper`.

Por padrão não usa microfone — mas pode usar, de forma opcional, pra gravar os dois lados de uma reunião (veja [Microfone opcional](#microfone-opcional-os-dois-lados-da-reunião) abaixo). Nenhuma API de transcrição online. O único acesso à rede é o **download único** dos pesos do modelo na primeira execução; daí em diante `local_files_only=True`.

## Baixar o .exe (recomendado)

Não precisa instalar Python.

1. Baixe **[Echo.exe](https://github.com/MouraFelipe/echo/releases/latest/download/Echo.exe)**
2. Dê dois cliques. O SmartScreen pode avisar (app sem certificado) — *Mais informações → Executar mesmo assim*.
3. Na primeira execução o modelo Whisper é baixado (~150 MB) para `%LOCALAPPDATA%\Echo\hf`. Depois funciona offline.
4. Se faltar DLL, instale o [Visual C++ Redistributable x64](https://aka.ms/vs/17/release/vc_redist.x64.exe).

O GitHub Actions gera esse `.exe` a cada push em `main` (`echo.spec` + PyInstaller onefile).

## Rodar do código (opcional)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python main.py
```

Gerar o `.exe` localmente no Windows:

```powershell
pip install pyinstaller==6.11.1
pyinstaller --noconfirm --clean echo.spec
# sai em dist\Echo.exe
```

## Assistente (grátis)

Depois de transcrever:

- **Resumir** — bullets do que foi dito
- **Tarefas** — combinados / prazos
- **Perguntar** — responde só com base no texto

No `.exe` isso é **100% local e gratuito**. Se o [Ollama](https://ollama.com) estiver aberto neste PC, o Echo usa o modelo instalado. Senão, entra um resumidor extrativo (sem nuvem, sem chave).

O preview na web usa Grok só quando você clica — não roda sozinho.

## Uso

1. **Diagnosticar** — lista os dispositivos **loopback** (campo Loopback) e os **microfones** (campo Microfone).
2. Idioma padrão **pt**. Modelo `base` (ou `tiny` / `small`).
3. **Iniciar**. Reproduza YouTube, reunião, filme.
4. Latência esperada: **chunk 6 s + inferência** (tipicamente 8–14 s no `base` em CPU).
5. **Parar** grava um `.txt` UTF-8 ao lado do executável (`transcripts\`).

Se o áudio cair ou o loopback sumir, a janela **não fecha** — a barra de status avisa.

## Microfone opcional — os dois lados da reunião

Por padrão o Echo só pega o que o **Windows reproduz** (o que os outros participantes falam), porque a maioria dos apps de reunião não reproduz o seu próprio microfone de volta no sistema. Pra gravar os dois lados:

1. No **Diagnosticar**, se houver um microfone disponível, o campo **Microfone** já vem com o dispositivo padrão do Windows pré-selecionado (em vez de "Nenhum (só sistema)"). Troque pra outro microfone ou pra "Nenhum" se preferir.
2. Clique em **Iniciar**. O Echo abre duas capturas em paralelo — loopback e microfone — cada uma com seu próprio modelo Whisper carregado.
3. Cada linha da transcrição vem marcada com quem falou: `[Sistema]` (o que veio do loopback) ou `[Você]` (o que veio do microfone).
4. Se o microfone falhar ou cair no meio da sessão, o Echo avisa na barra de status e **continua só com o sistema** — a sessão não é interrompida.

Isso roda dois modelos Whisper ao mesmo tempo (um pra cada fonte), então o uso de CPU e RAM dobra em relação ao modo só-sistema. Em máquinas mais fracas, prefira o modelo `tiny` quando usar os dois lados.

## Pipeline

1. Diagnóstico `get_loopback_device_info_generator()` (PyAudioWPatch)
2. Captura na **taxa nativa** (ex.: 48000 Hz estéreo)
3. Downmix mono + `scipy.signal.resample` → **16000 Hz**
4. Chunk **6 s**, hop **4,5 s**, overlap **1,5 s**
5. `faster-whisper` `word_timestamps=True`, `compute_type="int8"`
6. Dedup por timestamp de palavra (não por texto)

## Licença

MIT. Modelos Whisper seguem a licença original da OpenAI / Systran.
