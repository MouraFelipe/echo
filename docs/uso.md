# Guia de uso — Echo

O Echo captura o que o **Windows está reproduzindo** (YouTube, reunião, filme) e transcreve localmente. Por padrão não usa microfone; o microfone é opcional (veja abaixo).

## Pelo Echo.exe (recomendado)

1. Baixe o [Echo.exe](https://github.com/MouraFelipe/echo/releases/latest/download/Echo.exe) e dê dois cliques.
2. **Diagnosticar** — lista os dispositivos loopback (campo **Loopback**). Escolha o mesmo da saída de som (fone/caixa).
3. Idioma `pt`, modelo `base` (ou `tiny` / `small`).
4. **Iniciar** e reproduza o áudio. O texto aparece com ~8–14 s de atraso.
5. **Parar** grava um `.txt` em `transcripts\`. **Salvar** também oferece `.srt`.
6. **Resumir / Tarefas / Perguntar** — assistente local. Se o Ollama estiver aberto neste PC, ele entra no lugar do resumidor.

Se o YouTube estiver no HDMI e o Echo no Realtek, a transcrição vem vazia: os dois precisam ser o mesmo dispositivo.

## Gravando os dois lados de uma reunião (microfone opcional)

Se houver um microfone disponível, o campo **Microfone** já vem pré-selecionado com o dispositivo padrão do Windows (em vez de "Nenhum (só sistema)") assim que você clica em Diagnosticar. Pra também gravar a sua voz:

1. Confira o campo **Microfone** antes de clicar em Iniciar — troque o dispositivo ou escolha "Nenhum (só sistema)" se não quiser gravar sua voz dessa vez.
2. Clique em **Iniciar** normalmente. As duas capturas (loopback + microfone) rodam juntas.
3. A transcrição mistura as falas na ordem em que chegam, marcando `[Sistema]` ou `[Você]` em cada linha.
4. Se o microfone cair, uma mensagem avisa na barra de status e o Echo segue gravando só o sistema — não precisa reiniciar.

Com os dois lados ativos, dois modelos Whisper carregam ao mesmo tempo (mais RAM/CPU). Se a máquina for mais fraca, use o modelo `tiny`.

## Pelo código

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
```
