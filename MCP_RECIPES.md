# MCP recipes

How to get common jobs done quickly with the Opal Studio MCP server: which tools to
call, in what order, and the pitfalls that cost time. For what each tool and
parameter does, see [MCP_TOOLS.md](MCP_TOOLS.md).

These are approaches that have worked in real sessions. Add a recipe when you find
one, and fix a recipe as soon as it stops matching what the tools do. Mistakes worth
not repeating go under [Lessons learned](#lessons-learned) at the end.

---

## Open data and check it

1. `open_data(path=...)` with an image or a project folder (`.zarr`). The reply lists
   the dataset ID (`D1`, `D2`, ...), the channels and, for a project, its masks,
   positivity layers, cell types and regions, with layer IDs (`L1`, ...).
2. Read the pixel size in the reply. "pixel size unknown" means µm values (and
   pixel-size parameters of methods) are up to you: set it with `set_options`, or pass
   it to the method.

Pitfalls:
- Dataset and layer IDs belong to one server session. After the server restarts
  (e.g. after an update), open the data again; don't reuse old IDs.
- Layers can be named instead of numbered: `"StarDist"`, `"191Ir_DNA"`, or a unique
  part of a name.

## Look at the data before choosing a crop

1. Overview first: `render(channels=[<nuclear channel>], size=768)` with no box.
   Tissue often covers only part of the image; a box picked blind can land on empty
   background (the reply then says the channel "looks empty here").
2. Read the coordinates you want off the tick labels, which are dataset pixels.
3. Zoom in: `render(..., box=[x, y, width, height])`. 200 × 200 px is a good size for
   judging single nuclei at 1 µm/px.

## Show a mask on the image

- Outlines: `render(channels=[...], overlays=["<mask>"], box=[...])`. Good for judging
  the borders.
- Transparent fill: add `style="fill"`. Good for seeing at a glance what is and isn't
  covered. The fill opacity is fixed (40%).
- Nuclei vs cells: a project often has the nuclear mask (e.g. `StarDist`) and an
  expanded cell mask (e.g. `StarDist_Expand`). Ask which one the user means; "cell
  mask" can mean either.
- Use the same `box` across renders so the images can be compared directly.

## Crop to a region (e.g. a tumour)

1. Find out which region is which: `render(channels=[...], overlays=[<all region
   layers>], size=768)` draws each region's outline in its own colour, with a legend.
2. Crop to one: `render(channels=[...], overlays=["<mask>", "<region>"],
   region="<region>", style="fill", size=1200)`. `region=` sets the box to the
   region's bounding box; including the region in `overlays` draws its outline.
3. The box is a rectangle: the object count in the reply includes everything in it,
   also outside the outline. Say so when reporting it.

## Segment nuclei in an H&E (or IHC) scan with HoverFast

1. `segment(channels=["rgb"], method="hoverfast", params={"pixel_size": <µm/px>},
   wait_seconds=120)`.
   - `pixel_size` matters: HoverFast works at 40x (about 0.25 µm/px) and rescales the
     scan to that. A 20x scan is about 0.5.
   - For IHC, `params={"stain": "ihc_dab", ...}` segments the hematoxylin only.
   - It takes the brightfield RGB scan only: not fluorescence or IMC channels, nor the
     computed Hematoxylin channel.
2. The weights (4 MB) download on the first run.
3. Check it: `render(overlays=["HoverFast"], box=[...])` on a zoomed box.

## Find nuclei the segmentation missed

There is no tool for this, so it takes a short script on the data. The approach that
worked (StarDist on IMC DNA at 1 µm/px):

1. Get the nuclear channel and the mask for the area: read the mask from the project
   (`opal_studio.project_io.load_project(path).labels["<mask>"]`) and the channel
   from the source image.
2. Smooth the channel slightly (Gaussian, σ = 1 px) and threshold it to get "nucleus
   signal".
3. Remove everything the mask covers, grown by 1 px so the rims of segmented nuclei
   don't count, then a small morphological opening to drop slivers.
4. What remains, in pieces of at least about 15 px (a small nucleus at 1 µm/px), is a
   missed nucleus or a part of one the mask drew too small. Box each piece on the
   image.

The threshold decides the answer: Otsu's was too strict and found none of the dim
nuclei, while a lower fixed value found the faint ones (60 gave 24 in a crop of 484
nuclei; 90 gave the 9 clearest). Try two or three values and say which you used.
Pieces right next to a segmented nucleus may be under-segmentation rather than a
missed nucleus. Say which images came from such a script and which from `render`.

## Show images to the user

- Images that tools return sit inside the tool call, which chat interfaces often
  show collapsed. The user may not see them.
- Each rendered image is also saved as a PNG, and the reply gives its path. Give the
  user a clickable link: `[name](file:///C:/path/to/image.png)`.
- Images made by your own scripts: save them where the user can open them, and link
  them the same way.

## Long jobs

- `wait_seconds` is at most 120. If the job isn't done by then, the reply carries a
  job ID: `job(id=..., action="wait")`.
- Deep-learning segmentations of a whole slide can take minutes; segment a `box`
  first to check the settings.

---

## Lessons learned

What went wrong in real sessions, and what to do instead. Add to this list when
something costs time; each entry says what happened and the rule that follows.

- **Use the MCP server, not side scripts, when a tool can do it.** Users want to see
  what Opal Studio itself does. Write a script only for what no tool does (such as
  finding missed nuclei), and say which results came from it.
- **Look before you crop.** A box chosen without an overview landed on empty
  background. Render the whole dataset first and read the box off its ticks.
- **The user may not see the images.** Images inside tool calls are often collapsed
  in chat. Always give a clickable link to the saved PNG as well.
- **Ask which mask is meant.** "Cell mask" meant the nuclear mask to one user and the
  expanded one to the render. When a project has both, ask or show both.
- **Default thresholds can hide the answer.** Otsu's threshold found no missed nuclei
  at all, while the image plainly showed some. If a result contradicts what the image
  shows, check the threshold before reporting it; try a few values and report them.
- **IDs don't survive a server restart.** After an update the server restarts and its
  datasets are gone. Open the data again instead of reusing `D1`/`L5` from earlier.
- **Read the pixel size; don't assume it.** A dataset with an unknown pixel size makes
  µm-based parameters wrong (HoverFast's `pixel_size`, minimum areas, diameters).
  Check the `open_data` reply, and pass or set the real value.
- **Respect tool limits.** `wait_seconds` above 120 is rejected; poll the job instead.
  `render` has no fill-opacity setting; say so instead of promising one.
- **Say what a count covers.** Counts in a `render` reply are for the rectangle drawn,
  not for the region inside it.
- **Check a method's input before running it.** HoverFast takes only a brightfield
  RGB scan; on IMC or fluorescence data it can't run. Say so up front and suggest the
  methods that fit.
