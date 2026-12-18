Manga Translator - native portable edition

Start the server with Start_Server.bat in the Server folder, then double-click
Start_Client.bat in this folder. Python, Qt, fonts and the models used
by this edition are included. Copy the ENTIRE folder to move it; no installer
or original project folder is needed. OpenAI translation still needs internet.

Settings, batches, previews, statistics and local caches are stored under output
inside this folder. Existing saved outputs and previews follow the workspace
when the whole folder moves. Original uploaded files remain at their chosen
locations; translated pages have source backups inside the workspace.

Your current model, languages and font/detection settings are included. Saved
keys remain Windows-encrypted. On another computer or Windows account, enter
your API key again in Settings; the Admin key is optional. No plaintext keys
are included.

The bundle includes CUDA-enabled PyTorch for the existing native pipeline.
GPU acceleration uses the target PC's compatible NVIDIA driver; CPU operation
uses the included libraries. Model weights are local and no Hugging Face login
or model download is needed for this edition's pipeline.

Web interfaces, advanced editor screens, development tools, test datasets,
old outputs, alternate Flux models, local OCR and alternate upscalers are omitted.
The small Lite upscaler is included because the pipeline uses it to prepare
the LLM's reference images even when page upscaling is off.
The small ui and vendor directories contain configuration/cleanup libraries,
not web interfaces or separate applications. See LICENSE and the bundled
third-party package license files for their respective terms.
