# Manga Translator

A Windows desktop manga translator and library, with a catalog and recommendation server.

- [Client/](Client/README.md): the PyQt6 desktop app
- [Server/](Server/README.md): the catalog API, AniList importer and recommendation models
- [API_CONTRACT.md](API_CONTRACT.md): the API shared by both

Start the two separately: `Server/Start_Server.bat` first, then `Client/Start_Client.bat`.

![Component diagram](component-diagram.png)

## Credits

The client's translation code is based on
[meangrinch/MangaTranslator](https://github.com/meangrinch/MangaTranslator) v1.20.2,
licensed under [Apache-2.0](Client/LICENSE). The first commit of this repository holds
the original code, so comparing it with later commits shows every change. Modified
original files say so at the top.

## Not included

A clone does not run by itself. These parts are left out because of their size,
license or private content:

- `Client/runtime`, `Client/models` and `Client/fonts`: Python with its packages, model weights and fonts
- `Client/vendor`: third-party cleanup code, including code from
  [manga-image-translator](https://github.com/zyddnys/manga-image-translator) (GPL-3.0), and Hi-SAM
- the training checkpoints (`.pth`) of the recommendation models, which hold per-user data;
  the title weights the server reads are included
- saved settings, your images and passwords
