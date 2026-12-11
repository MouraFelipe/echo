# Changelog

## [Unreleased]

### Added
- Microfone opcional, capturado em paralelo ao loopback do sistema: grava os dois lados de uma reunião. Cada linha da transcrição é marcada com `[Sistema]` ou `[Você]`. Se o microfone falhar, a sessão continua só com o sistema.
- O campo Microfone agora pré-seleciona o dispositivo de gravação padrão do Windows automaticamente, quando houver um disponível (antes sempre começava em "Nenhum").
- Exportação de legendas `.srt` no Salvar, com tempo desde o Iniciar.
- Documentação alinhada ao app real (uso, configuração, roadmap).

### Fixed
- Blocos quase silenciosos não vão mais para o Whisper (evita alucinação).
- Parar avisa se o `.txt` da transcrição não gravou.

### Changed
- Rebrand de Voxa para Echo.
- Repositorio GitHub renomeado para `echo`.
