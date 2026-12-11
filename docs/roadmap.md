# Roadmap — Echo

## Feito

- [x] Captura WASAPI loopback (não microfone)
- [x] Interface gráfica (tkinter)
- [x] Transcrição local com faster-whisper
- [x] `Echo.exe` via PyInstaller + GitHub Actions
- [x] Assistente local (resumo, tarefas, pergunta)
- [x] Exportação `.txt` e `.srt`
- [x] Microfone opcional em paralelo ao loopback, com marcação `[Sistema]`/`[Você]` por linha (grava os dois lados de uma reunião)
- [x] Microfone padrão do Windows pré-selecionado automaticamente quando disponível (dá pra trocar ou voltar pra "Nenhum")

## Depois

- [ ] Ignorar faixas só de música (VAD mais agressivo)
- [ ] Escolher pasta padrão de `transcripts\`
- [ ] Atalho global Iniciar/Parar
- [ ] Manter o cache do Whisper se o usuário já tiver usado o Voxa (`%LOCALAPPDATA%\Voxa\hf`)
- [ ] Nível de áudio (medidor) também refletindo o microfone, hoje só mostra o sistema
