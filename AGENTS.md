## Project layout
- Client/ contains the desktop client.
- Server/ contains the catalog importer, database access and backend API work.
- Put server helper scripts in Server/scripts/ and server tests in Server/tests/.
- Put client tests in Client/tests/ and tests spanning both applications in tests/integration/.
- Create directories only when adding relevant files.

## Shared API contract
- Read [API_CONTRACT.md](API_CONTRACT.md) before changing client or server catalog behavior.
- Keep client requests, server responses and relevant checks consistent with the contract.
- Clients read catalog data and covers from this server; AniList imports run separately.
- Read [the schema](Server/docs/manga-schema.md) before changing database behavior.

## Server commands
- [Server/README.md](Server/README.md) contains setup, connection and import instructions.
- Start the server with [Start_Server.bat](Server/Start_Server.bat) and the client with [Start_Client.bat](Client/Start_Client.bat).
- From Server/, start the catalog API with `.\.venv\Scripts\python.exe scripts/serve_api.py` and enter the PostgreSQL password privately. The default HTTP address is http://127.0.0.1:8000.
- From Server/, import or resume with `.\.venv\Scripts\python.exe -u scripts/import_anilist.py --all --resume`.
- From Server/, run checks with `.\.venv\Scripts\python.exe -m unittest discover -s tests -v`.
- HTTP checks use fixtures. Database checks require TEST_DATABASE_URL pointing to a disposable test database.
- Keep CF training in its existing CSV. Store live app activity separately in app_profiles and user_manga_activity; do not rewrite the training/evaluation CSVs.
- Run relevant available checks after changes and report any checks that could not run.

## YAGNI
- Don't build it until you need it.
