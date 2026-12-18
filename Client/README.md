# Manga Translator client

Based on [meangrinch/MangaTranslator](https://github.com/meangrinch/MangaTranslator)
v1.20.2 and modified; licensed under [Apache-2.0](LICENSE).

Start the catalog server with **Server/Start_Server.bat**, then open the client with
**Client/Start_Client.bat**. The client asks for the server address on its first run;
on the same PC it is `http://127.0.0.1:8000`.
Python, dependencies, fonts and models are included in this folder.

## Current flow

1. Click **Add manga**.
2. Search and click a title to open its manga details page. No image files are required.
3. Use **Upload images** to add your image files. Canceling the file picker leaves the current batch intact.
4. Uploading images opens the existing three-pane workspace. Configure translation access in
   **Settings** before translating. Its translation pipeline, settings,
   previews, statistics, cancellation and ZIP export are reused.
5. Use **Library** to return home. History shows one card per manga, most recently
   used first, with your rating as five stars (each half star is one point of the
   0–10 rating; "Not rated" when unset). All batches remain separately resumable on
   that manga's details page, including their images and statistics.

Click the **Translate batch** heading and choose **Enlarge bubble text** to only make
the existing lettering inside speech bubbles larger, without translating. It runs on
this PC with OpenCV, one page per CPU core in separate processes, so the window stays
responsive (a 1,242-page batch in about 30 s, after a second to start them); no API
key, model or network is used. **Text size** offers **Up to 1.25×**, **Up to 1.5×**,
**Up to 1.75×**, and **Fill each bubble**. Choosing a different size after starting a batch offers
**Restart enlargement**, which processes every original page again. Switching back to the batch's
last used size restores the usual action. With a size limit, the app aims for the selected size.
Horizontal text can extend past its bubble or caption box when it needs more room and there is
space around it. Caption boxes keep their original line breaks. **Fill each bubble**
never spills: each text grows as large as its own bubble allows. Spilled text never covers
another bubble or another spill: where the full size would, it spills less, in steps of
1/8, down to the size that fits inside; text that grows by under 2% more by spilling
stays inside. Vertical writing or anything not read as words stays at the size that fits. Horizontal lettering
(English, Korean) is re-wrapped word by word so it can use the whole bubble; vertical
Japanese keeps its columns and grows as one block. Spiky "shout" glows are found too,
even where their white runs into a shirt, the sky, a white panel round them or the page's
white background; their spikes stay as drawn, and a glow whose last line its spikes cut
off stays as it is. Lettering on a pale bubble that the art shows through faintly grows
too, and so does a two-lobed bubble's text.
Pale artwork showing through an outlined bubble stays in place while its darker
words enlarge; the lettering's old location is filled from its surroundings.
The choice of mode and size is remembered. A letter drawn over a
panel border is lifted off it and moves with its word; two texts sharing one bubble each
re-wrap in their own part, divided at the waist of joined balloons. Each passage
centers on its own bubble and stays centered even when enlarged past the outline.
It grows less if it would overlap another passage or cross the page edge.
Diagonally joined balloons are separated before their words re-wrap, including
when their text lines share the same rows, so their words stay in their own passage.
Words are told apart by their spacing, compared with the
letter spacing of the bubble's own font, so tightly lettered lines re-wrap too, while
"HUH...?" stays in one piece and a kerned letter, as the Y of an italic EXACTLY, stays
with its word; a gap a pixel wider than the font's usual letter gap stays inside a word,
so small lettering such as a 14-pixel "IS FINAL." is read as words. Small lettering in a
large bubble or glow, "...MARIA!!" or a column of dots covering under 1% of it, grows too
when it is two marks or more near the bubble's middle.
Short words such as “AH!” also grow when they occupy under half a percent of a
clearly outlined bubble; their letters are checked rather than their share of its area.
Faces and other white areas of
the art are left alone: a mouth or an eye is not lettering, nor is a mark or two near an
outline or off to one side. Clearly outlined bubbles cropped by one page edge
grow too when their complete lettering fits on the visible paper. Lines whose last
letter runs into the bubble's outline, and lettering half on a bubble's white and half
outlined in white over the art stay unchanged. The ZIP names these pages
`*_enlarged.png`.

Light lettering in outlined dark bubbles also enlarges and stays within the bubble.
**Include text on screentone** (on by default, remembered) also enlarges lettering edged
in white on a dot screen, a gradient or black: tinted bubbles, black caption boxes,
gradient boxes fading to white and narration over the art. Such text grows over the
smooth tone round it, never past an outline, a drawn line or other lettering, and stays
near its place and in its own box; lines set so close they run together grow as one
block, so their words keep their order; texts sharing one
stretch of tone split it between them. Its old spot is filled with tone copied from
beside it, so a screen's dots stay dots. Text that a drawn line runs into stays as it
is, since the line could not be redrawn under it. Turn the option off if it changes art
it should not.

**Include outside-bubble text (experimental)** enlarges detected captions and
narration over artwork. It keeps their layout and reconstructs the artwork beneath
the old letters. This option starts off and remembers your choice. With **Fill each
bubble**, outside text grows up to 1.75×.

Right-click a History cover and choose **Delete** to move that manga's batches,
saved results, backups, previews and reading progress into one Windows Recycle
Bin folder. While a batch translates or saves a ZIP, that batch (and its manga
as a whole) cannot be deleted; other batches and titles can. Original
uploads and files still used by another manga are kept.
On a manga's details page, right-click a batch row and choose **Delete** to recycle
only that batch the same way; the manga's other batches stay, and deleting its last
batch returns to the library.
Large batches are checked and recycled in a background worker. A progress dialog
shows the current step while Windows moves the files; workspace edits wait until
the move or recovery finishes, and the window keeps responding.
Once a manga's last batch is deleted, the title has left your library: its rating,
status and chapter progress are removed here and, when synced, from the catalog
server, so they no longer shape your recommendations. Restoring the batch from the
Recycle Bin brings back the batch but not the rating. **Clear batch** keeps the
title open and removes nothing. Titles removed before this was added kept their
activity; the first start with this version removes it for every unrated title
without a History batch, once.
To recover a deleted manga, close the app, restore its folder in the Recycle
Bin, then restart the app. Recovery instructions are also inside that folder.
Windows Defender and Windows Search open a file for a moment after it is written or
moved, and a folder cannot go to the Recycle Bin while a file in it is open, so the
app asks again for about 4 seconds before it reports that a file stayed open;
nothing is deleted then.

Click a cover in History to open its manga details page.
This page shows the cover, a personal rating from 0 to 10, an upload button,
and that title's previous translation batches. Ratings are saved by title ID
locally; zero is a valid rating and **Not rated** clears it.
Reading status and Favorite are also editable on this page.
The started date is set when a title first gets a status other than Plan to read
(adding it sets Reading), and the completed date when you choose Completed.
Choosing Rereading shows **Total rereads**, starting at 1. The normal library
syncs these choices, ratings and chapter progress to your catalog server
under a persistent app profile. The sync message reports whether changes reached
the server; **Retry sync** sends pending changes again. Changes remain saved
locally while the server is unavailable and resume on reopening the app.
Your profile credential is protected by Windows on this account. Keeping the complete
client folder preserves its identity when moving it on the same Windows account.
Demo activity stays separate and local.
Chapters are detected for Japanese manga. Chapter numbers in page file or folder
names (第12話, 12話, Chapter 12, c012) are used first; otherwise, once a batch is
translated, short chapter titles such as 第12話 in the recognized Japanese text start
a chapter. Each batch row shows its chapters and when the batch was created, or
**Batch N · date · No chapter detected**. **Edit chapters** sets which page starts
each chapter; **Use detected chapters** removes the correction. A chapter counts as
read once its last page in a batch has a saved translation, and the highest such
chapter syncs as chapter progress. Volume progress remains unknown.
In the workspace, hover over the narrow strip along the left edge of the thumbnail
panel to show chapter buttons. Click one to jump both panes to its first page;
move the pointer away to hide the buttons. Fractional chapters have separate buttons,
and **Edit chapters** corrections also apply to these jumps.
The details upload button already knows the title. It, **Add images to this manga…**
and **＋ Upload images** open the native image picker directly. Dropping a folder
takes its images and subfolders: a downloaded title's `Ch.1`, `Ch.2`, … `Ch.10`
folders come in chapter order, and their names give the chapters. Each previous batch has a translation progress bar and **Read** /
**Open in workspace** buttons. Clicking the row opens the batch in the workspace.
**Read** becomes available after the first page is processed, including during translation or enlargement.
Failed pages use their original images when available. Pages still in progress are added when you click **Read** again after they finish.

**Read** opens one folder in File Explorer with all available pages. Chapter and page names
such as `Ch.00026.000_P00001` carry over from the workspace, with the saved image's extension.
Other pages are numbered in batch order (`001.png`, `002.png`, …). The folder is rebuilt under `output/native-app/reading-<batch ID>/`
each time, using hard links where possible, and goes to the Recycle Bin with its batch.
Reading preserves the active workspace.

Manga details and the batch workspace share a header with the manga cover and
title, navigation, page actions and Settings in consistent positions. In a batch,
click **Manga details** to return to that title, or **Library** to return home.
The batch header has separate **Clear batch** and **Add images to this manga…** buttons.
**Clear batch** deletes the batch, like **Delete** on its row in the manga's details:
its saved results, previews and statistics go to the Windows Recycle Bin, and its row
leaves the history. The title stays open, so **Add images to this manga…** starts a new
batch of it straight away. Original uploads are kept.
With no title (for example after deleting the manga), the button reads **＋ Upload images**
and asks for the title first.
Long titles shorten visually; their full text is available on hover.

The page preview shows the whole batch as one continuous vertical scroll, each
page at its source pixel size (Ctrl+drag or Ctrl+wheel zooms; Ctrl+double-click
returns to original size). A mouse-wheel notch moves a third of the preview, and one
page card in the thumbnail list (with Windows' default of three lines per notch;
more lines in Windows' mouse settings scroll further). Scrolling saves only where the
view is; chapter progress, which re-reads every batch of the manga, is worked out again
only after pages change, so a finished batch scrolls without pauses. Click a thumbnail to jump to that page; the
thumbnail of the page in view stays highlighted while scrolling. Each page shows
its translation once finished. Opening a saved batch checks its files and reads
page sizes in a background worker, with a loading dialog while that finishes.
The visible page area repaints after scrolls so old page pixels do not remain.
Previews decode in background workers; dragging the
scrollbar past a page does not wait for its image to load. The page preview gets extra window space; the translation column stays narrow,
including when restoring older saved layouts. Its main controls show a concise
batch status, a **Model** dropdown, Translate, progress and ZIP export. The dropdown
lists **Cheapest** (GPT-5.4 mini, low, ≈ $0.009–0.017/page), **Mid-price** (GPT-5.4,
low, ≈ $0.04–0.07/page) and **Most expensive** (GPT-5.4, medium,
≈ $0.17–0.24/page, estimated: medium reasoning adds about 10,000 output tokens per
page). The other ranges were measured on Jujutsu Kaisen batches in overlay mode with a
glossary. GPT-5.4 mini with medium reasoning cost about as much as Mid-price
($0.05–0.07/page), so it is no longer a preset; a saved choice of it stays selectable.
It uses the same saved setting as **Settings** and is locked while translating. **Statistics & per-image details**
is always shown below them: timing, tokens, costs, billing notes and the per-image table.
With an OpenAI Admin key in **Settings**, billed spend replaces the per-image estimates
(marked **(est)**). OpenAI's billing runs a few minutes behind, so a check that
reports less than 90% of the estimated spend keeps the estimates and shows how much
billing has reported so far. After the batch, billing is read every 2 minutes until it
covers the estimates or stops changing for three readings (for up to 20 minutes;
keep the app open), and the billed amount is then allocated to the images.
A batch started while an earlier batch's spend is still being billed leaves the part
billing has not reported yet out of its own baseline, so late billing for the earlier
batch is not allocated to the new one. This uses the earlier batch's estimate and works
while the app stays open between batches. A request cut off by **Abort** has no reported
usage, so its page keeps **(est)** and a `+`: OpenAI may still bill it.
Each page waits up to 10 minutes for OpenAI's reply; medium reasoning on a dense page can
take several. A page whose reply takes longer fails with that reason and is not sent again,
because OpenAI may still finish and bill the first request. Translate it again later.
Connection failures, where the request never reached OpenAI, are still retried.

Library, details and title selection use the original workspace's dark palette.
The mouse Back side button, Esc, the keyboard Browser Back key and Alt+Left
return from the workspace to its manga details, then to the library. At the library
they do nothing. Modal dialogs keep control of their own input.

## Translation consistency

Pages are translated one at a time, in order. Each request includes the previous pages'
text as `source || translation`, so names and speech levels already used are repeated
instead of re-translated, and every page sees the glossary updates of the pages before it.
The model is asked to decide who says each line and to whom before translating, including
off-panel speakers such as the other end of a phone call. Each line keeps its own speaker's
speech level instead of taking a neighbouring line's, and inner thoughts use the plain form.

Each catalog manga also has a glossary with two parts: names and terms (고유명사)
and each character's speech level toward others (말투), with how they address them.
Every translation request for that manga includes the whole glossary (above 150
names: recently seen and frequent names) at the end of the system prompt. That part
of the request is the same on every page and the glossary only grows at its end, so
the provider can bill most of it at the cached-input price. Each reply may suggest new
names and speech levels, which are saved as soon as its page finishes, so the next page
of the same batch already uses them. Speech levels are reported for every named speaker
the model can identify; the listener is left empty when unclear, and such a row keeps
no form of address (선배 suits one listener, not everyone). The prompt lists such a row
for "no particular listener" only, so it does not override how a speaker talks to someone specific. Replies may also correct a stored name translation
when the page clearly shows it is wrong (for example through furigana). A corrected
name, or a different speech level for the same speaker and listener, replaces the
stored one only when the next report for that name or pair repeats it, so one page's
guess cannot rename a character or change a relationship. Renaming a character also
renames it in the speech levels. Pages already translated keep the old wording.

Glossaries are stored per title under `output/native-app/glossaries/<manga id>.json`
(demo titles under the demo library) and are kept when a batch or title is removed.
There is no editor; delete a title's file to start its glossary again. Translation
caching is off while a glossary is used, because the glossary changes between pages.

The app ships without the FLUX.2 Klein 4B inpainting model (about 5.2 GB), which only
runs when overlay mode is off. Settings shows whether it is installed and offers
**Download**: a separate process fetches `Disty0/FLUX.2-klein-4B-SDNQ-4bit-dynamic` from
Hugging Face into `models/flux`, while the app itself stays offline. A cancelled download
resumes next time. Settings will not save with overlay off until the model is installed.

Overlay mode does not inpaint, but a translated outside-bubble caption on a plain
background (the area around its box is one colour, ignoring straight border and rule
lines) is drawn on a patch of that colour, so the original lettering does not show
through, with the text in a contrasting colour. Sound effects (`<SFX>`), text over
artwork and badges of another colour than their surroundings keep the original pixels
under the translation.

In overlay mode the translation reply may tighten the box of outside-bubble text. A box
that keeps less than half of the detected text area is ignored, so a caption's whole
translation is never crammed into one end of it, and captions at least 3× taller than
wide are always drawn vertically, whatever orientation the reply gives. An empty
`locations` reply written as `[]` or `null` is treated as no refinements.
A speech bubble the reply marks unreadable (`[OCR FAILED]`) is asked for once more in a
small request of its own, with the page; if that fails too, the bubble keeps its source
text. Unreadable outside-bubble text is not retried.
When a side column at least 3× taller than wide is detected as a speech bubble but its
segmentation covers under 70% of its height, the whole detected box is cleaned and used
for the translation, instead of only the segmented top.

## Demo mode

On the library screen, click **Demo mode** to open your separate demo library.
The first time, it fills its History with a sample: 14 well-known
titles with invented scores and dates, all marked Reading (Kingdom and Chainsaw Man
are unrated). Each title has one batch of three
dummy pages drawn by the app, marked "Dummy image"; they are not real manga
pages. The sample is added only once, and only to an empty demo library, so
titles you delete stay deleted. Use the normal server title search to upload and
translate your own images.

With the catalog server, the demo library syncs under one shared demo profile,
the same on every computer: its ID and credential are built into the client, so
this PC and a laptop with a copy of the client show the same demo recommendations.
Each computer (and each server address) sends the sample once in full, with its
exact 0–100 scores and Reading status. A sample rating you changed is sent with your value. The Recommendations
shelf leaves out the titles in the demo History. Your normal profile never receives demo activity, and retraining
leaves demo profiles out. Without the server, demo activity stays on this
computer and the shelf is hidden. Demo work, ratings and reading folders persist between sessions under
`output/native-app/demo/workspace/`, including translated run files.

The entry button disappears while demo is open. **Exit demo** returns to your
real library and active batch. Demo uses the existing translation settings and
pipeline; clicking Translate runs a normal translation request. Search requires
the catalog server. There is no automatic sample data or reset on reopening.

You can switch between your library and the demo while a batch is translating.
The translation keeps going in the background and saves to the library it
belongs to; the button back to that library shows its progress (for example
**Exit demo · translating 3/10**). Only one translation runs at a time, so
Translate in the other library waits until it finishes. Return to its library to
see the pages or abort it. Switching waits while a translation is aborting or a
ZIP is being saved, and closing the app stops both libraries' translations.

Demo checks run from this folder with
`.\runtime\python.exe -B -m unittest discover -s tests -p test_demo_mode.py -v`.

## Server catalog

Start the catalog API before this client. The catalog address defaults to `http://127.0.0.1:8000`. Search calls
`GET /v1/mangas?search=...&limit=10` after a short typing pause and reads results
from your server's database. Only titles already imported can appear; see
[server setup and import instructions](../Server/README.md). Try **One Piece**
once it has been imported. Connection errors appear in the search dialog.

Covers come from the server's cover endpoint and are cached under
`output/cache/catalog/` by server address, manga ID and cover version. An unchanged
version reuses its cached image; missing or unavailable covers show a title
placeholder. Saved batches retain the selected AniList ID and cover version.
The title ID is the same AniList manga ID used by the server and training CSV.
Translation and personal ratings continue to use the existing local workflow.

For another server address, set `MANGA_CATALOG_URL` in the environment used to
launch the client. From this folder, for example:

```powershell
$env:MANGA_CATALOG_URL = 'http://192.168.1.20:8000'
.\runtime\python.exe -B -m native_app
```

The other PC must have a reachable API listening on that address. Catalog
configuration is separate from the translation API settings.

### Running the client on another computer

Copy the whole `Client` folder (keep `editor_sessions`: finished batches read
their chapter titles from it once) and double-click **Start_Client.bat** inside
it. It opens only the client and never starts the API, so no server or database
is needed on that computer. The first run asks for the catalog server address,
for example your PC's Tailscale address `https://my-pc.tail1234.ts.net` (see
[Server/README.md](../Server/README.md#reaching-the-api-from-another-network-tailscale)),
and keeps it in `catalog-server.txt` in this folder; edit or delete that file to
change it. Enter the OpenAI API key again in Settings: saved keys are
encrypted for the Windows account that saved them. Library sync uses a separate
app profile for each server address, so this computer registers its own
profile: ratings and chapter progress from the copied library sync to it, but
reading status and favorites set under the other address start empty. See the shared
[API contract](../API_CONTRACT.md) for request and response fields.

Recommendations load up to 20 titles from
`/v1/mangas/recommendations?limit=20&model=…` at startup, preserving the server's
order. Once your History holds at least one title (the cut-off,
`RECOMMENDATION_CUTOFF` in `native_app/window.py`), the request carries the app
profile credential; with an empty History it does not, and the shelf shows
**인기순** even if titles you removed from History still have synced activity.
Your library always uses
the [BIPN model](../Server/README.md#bipn-recommendations) (top 3 behaviors), which
picks from any title in your library and also reads statuses, scores, progress and
dates. The shelf is one scrolling row; in demo mode it spreads out into 2 rows of
10 that fit the window width. In demo mode, **LightGCN** and **BIPN** buttons at the top of the library
switch the demo's model; the one in use is highlighted and reads
**● LightGCN · on** or **● BIPN · on**. The demo's choice is saved in the settings
(BIPN by default) and the shelf reloads when you switch. LightGCN needs liked
titles among the synced ratings and uses its
[LightGCN model](../Server/README.md#lightgcn-recommendations). Model picks are
labeled **맞춤 추천 · LightGCN** or **맞춤 추천 · BIPN**. Otherwise the shelf shows **인기순**, a separately
refreshed AniList top-100 snapshot matched to the server's catalog (see
[the refresh command](../Server/README.md#import)). The shelf loads again after a
changed rating or a newly listed title syncs. Covers use the same cache as title
search. Demo mode hides the shelf. If loading fails, start the catalog server and
click **Retry** on the shelf.
`catalog/development.json` and its fictional covers remain explicit offline test
fixtures; the running client does not use them as a fallback.

Settings, caches, saved batches, previews and outputs are under
`output/`. Image paths
selected by the user are read as inputs; processing creates its own source copies.

## Checks

From this folder, run:

```powershell
$env:QT_QPA_PLATFORM = 'offscreen'
.\runtime\python.exe -B -m unittest discover -s tests -v
```

Tests use temporary workspaces, a local HTTP fixture and a fake translation worker.
They make no model requests and do not load GPU models.

