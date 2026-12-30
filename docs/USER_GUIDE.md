# NegPy User Guide

NegPy turns scans of film negatives and slides into finished pictures. It works like a darkroom: you pick a paper, then set brightness, contrast and color. Your original files never change; NegPy keeps your edits in its own database.

For the math behind each step, read [PIPELINE.md](PIPELINE.md).

---

## 1. The Big Picture

### Words in this guide

*   **Roll**: a group of frames, usually one film. What a roll shares is on the Roll tab.
*   **Folder roll**: a roll of the image files in one folder. New files in the folder join it.
*   **Virtual roll**: a roll of a fixed list of frames, from any folders. New files never join it.
*   **Density**: how dark a part of the negative or the print is. A dense negative is dark; on a print, more density is darker.
*   **Print Density**: how light or dark the print is, like the exposure time under an enlarger.
*   **Grade**: the contrast of the print, like the contrast grade of darkroom paper. NegPy uses the ISO-R scale, where a lower number gives more contrast.
*   **Stop**: a doubling of light. +1 stop is twice the light, −1 stop half.
*   **Print stock**: the paper the picture prints on. Each paper has its own contrast and colors.
*   **Filtration**: color correction, like the color filters of an enlarger.
*   **Dodge and burn**: making one area of the print lighter (dodge) or darker (burn).
*   **Shadows, midtones, highlights**: the dark, middle and bright parts of the picture.
*   **Toe and shoulder**: the dark end and the bright end of the paper's curve, where tones get closer together.
*   **Rebate**: the border of the film around the picture.

### Screen layout

*   **Canvas** (center): the picture. Scroll or pinch to zoom, drag to pan, and double-click to switch between fit and 100%. An edit shows immediately, and the full detail of the scan follows. Right-click for view options, copy and paste of settings, resets and **Unload**.
*   **Film Strip** (bottom): the open frames in one row. Drag its top edge to resize it. The arrow on that edge, or `Ctrl+[`, closes and opens it.
*   **Toolbar** (above the canvas): **Photo** holds the frame arrows, zoom, the **Print** menu (Before / After and the peeks), **Roll Average**, **Overlays**, rotate, **Tools** (crop, pickers, masks, retouching), undo and **Export**. **Export** does what the Export panel's button does, and its chevron picks the frames. **Roll** holds the Film Strip's import, filter, sort and roll actions. A narrow window hides some of the buttons. The **⋯** menu holds every action, **Preferences…** included.
*   **Controls** (right): the tabs **Library**, **Roll**, **Frame**, **Metadata**, **Export** and **Scan**. Only Roll and Frame change the picture. The arrow beside the panel, or `Ctrl+]`, hides and shows it. Drag the panel by its top edge to float it.
*   **Frame Info** (`I`): the line below the canvas. It shows the frame count, file name, film and size on the left, the print recipe on the right, and messages in the middle. A running job fills the bar along its top edge, one segment per frame for a short batch; **Abort** stops it.

**Shift+H** hides the panels, and **Reset Panel Layout** (Preferences → Interface, or `Ctrl+Shift+L`) restores them. With nothing open, the canvas offers **Load Scans…** and **Take the Tour**.

### The workflow

1.  On the **Library** tab, import a folder as a roll and open it. To scan a film with NegPy, click **Scan New Roll…** (§13).
2.  On the **Roll** tab, check **Setup** (film type and scanner).
3.  On **Frame › Geometry**, crop and straighten. Then run **Roll Analysis** on the Roll tab, so the frames match.
4.  On **Frame › Basic**, set brightness, contrast and color. Most frames need no more. The other **Frame** tabs have every control: **Exposure**, the look (**Look**), and dust removal (**Finish**).
5.  Export on the **Export** tab.

| Tab | Cards |
|---|---|
| **Roll** | Setup · Raw Decode · Optics · Calibration · Metering · Roll Analysis · Frame Assembly |
| **Frame › Basic** | The controls most frames need · Favorites · Presets |
| **Frame › Geometry** | Crop · Straighten |
| **Frame › Exposure** | Tone · Filtration · Paper Response · Dodge & Burn |
| **Frame › Look** | Lab · Alternative Processes · Toning |
| **Frame › Finish** | Retouch · Finishing |
| **Frame › History** (clock) | Work prints · Edit history |
| **Metadata** | Fields · Presets · My Gear |
| **Export** | File · Proof · Presets · Alongside Exports |
| **Scan** | Scanner · the scanner's cards · Output |

### Using the controls

On a slider, click the value to type a number, and double-click the handle or the name to reset. Click the line beside the handle to move one step to that side (**Shift** for ten), and hold to repeat. Press and move to drag (**Shift** for fine steps). The brighter part of the line shows how far the value is from its default. The handles of the color sliders take the color you add. The name, the value and a gray handle are dim until you change the slider. A chevron hides fine-tune controls, and it is white while one of them is changed. The number on a tab, a card or a closed fold counts the changes. On a dropdown, **‹** and **›** step through the choices. Each card has a reset arrow and an **ⓘ** that opens its part of this guide. There, `Ctrl++`, `Ctrl+-` and `Ctrl+0` change the size of the text. Hold a card's eye to see the frame without it.

A tab with several cards has a bar such as **3 of 5 cards edited**, with reset, **Reset to Roll**, **Apply** and collapse for the whole tab. On the Roll and Metadata tabs, the bar names the cards this frame keeps for itself, and **Apply** gives them to the roll. On a Frame tab, it copies the tab to other frames.

### Frame or roll

Each card on the **Roll** and **Metadata** tabs has the choice **Frame** | **Roll** on its header. The lit one shows where the card's values live.

*   The card follows the roll until you edit it on this frame. **Frame** keeps the values on this frame only.
*   On a frame with its own values, **Roll** opens a menu. **Use the Roll's Values** puts the roll's values back on the card. **Give These Values to the Roll** changes the roll, and every frame that follows it.
*   To make frames follow the roll again on a Roll tab card, copy it from a frame that follows the roll, then paste it onto them.
*   A card on a **Frame** tab holds this frame's own values. Its copy button, **Apply to Frames**, copies them once to the selection or the whole roll.

Right-click a card header for **Copy Card Settings**, **Apply to Frames…** (on a Frame tab) and **Undo Change to Several Frames**. After an Apply, Paste, Reset or Roll push to several frames, the info line below the picture also offers **Undo**, which puts every frame back at once. It works until your next edit. A setting that changed again after the push keeps its new value. On frames that are not one roll, **Roll** is gray until you save them as a roll.

### What carries to the next frame

A new frame gets the roll's film type, and the crop, print stock and Lab settings of the last frame you edited. The look (brightness, color, dodge and burn, toning) starts clean. **Preferences → Frames & Edits → Persistent Settings…** sets what carries. Optics, Recovery, the sensor profile and Hue Trim carry to camera RAW frames only. A roll that **Scan New Roll…** starts takes the film, crop and look you chose in its window instead.

In a new roll, the first frame that clearly shows slide film or a color negative sets the Film Mode of the whole roll. The line under the photo says so, and **Undo** takes it back. A roll with an edited frame or a Film Mode of its own never changes. In no roll, NegPy checks each frame as you open it.

**Reset Settings** returns a frame to the defaults. It does not change the scanning choices on the **Setup** card.

### Viewing

*   **Before / After** (`\`, or the **Print** menu): splits the canvas between the default conversion and your edit. Hold `\` to see the default alone. To compare with an earlier version, right-click it in **History**.
*   **Flat Scan** (`M`, or the **Print** menu): shows the flat master and keeps it on the canvas while you edit. Controls that change only the print gray out. Hold `M` to show it only while the key is down.
*   **Peeks**: hold `N` for the scan as loaded (the negative) and `P` for the camera's own JPEG. The **Print** menu has them too.
*   **Roll Average** (`U`, or the **Print** menu): prints this frame on the average and changes nothing. The bar has **Luma**, **Color** and **Cast**; right-click one to turn them all on or off. The averages the frame has now show after **Applied**. On a frame in a scene, **Scene** and **Roll** choose which average. **Apply** saves them to the frame. The view stays open when you go to the next frame.
*   **Roll Average** button (filmstrip icon on the toolbar): opens the **Roll Average** bar. It is lit while the frame uses an average. Right-click turns every average on or off at once, as one edit. An amber icon marks a frame far from the roll color.
*   **Export Size** (**Print** menu): shows the frame as it exports, at the size the **Export** panel sets, at 100%. Use it to judge sharpening and grain. It updates a moment after each edit.
*   **Grain Focuser** (`Shift+L`, **Overlays** menu): a magnifier at the pointer that shows the exported pixels at their true size, with a sharpness number.
*   **Reference View** (`Shift+R`): pins this frame beside the canvas, to match other frames to it.
*   **Probe at Cursor** (`Shift+I`, **Overlays** menu): shows the density and zone under the pointer.
*   **Find** (`Ctrl+K`): finds any slider, card or action by name, or by another app's word (*contrast* finds **ISO-R Grade**). A command that turns something on or off also shows if it is **On** or **Off** now. It shows neither if the photo or the device has no use for it.

`Esc` closes any peek or split. In a proof it puts back the edit you started with. While you type in a box, the first `Esc` leaves the box. In a search or filter box it also clears the search.

### Proofs

A proof shows your photo and other versions of it side by side. White corner marks show the one your edit is on. **Test Strip**, **Ring-around**, **Paper Test Strip** and **Pick Better** all work this way.

*   **Pick**: click a version. It moves to the center, and new versions print around it. In **Paper Test Strip** the papers stay in place and the marks move. With the keys, the arrows move a white frame and `Space` picks the version in it.
*   **From start**: the line below the photo shows how far your picks moved the edit, for example "ISO-R Grade 103 → 94".
*   **Look closer**: scroll to zoom and drag to move. The tiles stay in place, and every tile shows the same part of the photo.
*   **Fine**, **Medium** and **Coarse**: how far the versions are from your edit.
*   **Undo** (`Ctrl+Z`): goes back one pick.
*   **Keep** (`Enter`): closes the proof and saves the marked version, as one undo step.
*   **Cancel** (`Esc`): closes the proof and puts back the edit you started with.

A change to any other control also keeps the marked version and closes the proof.

### Pick Better

**Pick Better** (the balance scale on the Exposure tab's bar) helps when you are not sure which slider to move. It is a proof with two versions beside your edit. Click the better one, or **Skip** when you see no better one. Each round tunes one control, and later rounds repeat in finer steps. **Custom Routing** sets the order of the controls.

### The tour

**Take the Tour** (⋯ → **Help**) walks through NegPy in short chapters. With nothing open, **Load Demo Negative** opens a sample. `Esc` ends the tour; the next one offers **Resume Where You Left Off**.

### macOS and Windows

`Ctrl` in this guide is `⌘` on macOS, where the menu bar holds Preferences (**NegPy**), adding frames and export (**File**), undo and copied settings (**Edit**), zoom and views (**View**), window commands (**Window**), and the tour and update checks (**Help**).

If Windows blocks the default data folder, NegPy suggests `%LOCALAPPDATA%\NegPy\data`. Click the path to pick another, then **Use This Folder**. Nothing is copied. `NEGPY_USER_DIR` overrides the choice.

### Command line and automation

Scripts and other tools can start NegPy from the command line, for example to open a scan for editing or to make previews.

`NegPy <file> [<file>…]` opens the files and shows the first one. A folder opens all of its images. If NegPy is already open, the files open in that window and the window comes to the front. On Linux, **Open With NegPy** in a file manager also opens the files. A second start with no files stops with an error, because one copy of NegPy uses a data folder at a time.

The command can also set how NegPy exports these files, so the next step of the workflow finds the result. The settings apply until you close NegPy, and only to these files:

| Flag | Value |
|------|-------|
| `--preset <name>` | A saved export preset. The other flags change its values. |
| `--intent` | `print`, `flat` or `linear` |
| `--format` | `jpeg`, `tiff`, `png`, `jxl` or `webp` |
| `--bit-depth` | `8` or `16` |
| `--quality` | 1 to 100, for JPEG and WebP |
| `--color-space` or `--profile` | A color space such as `srgb` or `adobe-rgb`, or the path of an ICC file |
| `--original-size`, `--long-edge <px>` or `--print-size <cm>` with `--dpi` | The size |
| `--ratio` | The paper ratio, such as `3:2` |
| `--output-dir <folder>` and `--filename <pattern>` | Where the file goes and its name |
| `--no-overwrite` | Ask before an export replaces a file. Without it, an export replaces the earlier one. |
| `--quit-after-export` | After a good export, NegPy closes. If NegPy was already open, its window goes to the taskbar. |

For such a frame, the Export tab hides the settings that the command set and lists them at the top. Presets are off for the frame. If a flag has a bad value, NegPy does not start and writes the error to `negpy.log`.

#### Make previews without a window

`NegPy --render <file or folder>… --format jpeg --long-edge 1600 --output-dir <folder>` writes a positive of each scan and exits. A folder gives all of its scans, without its subfolders. Use the export flags above, except `--intent linear` and `--quit-after-export`.

*   A scan you edited in NegPy uses its edit. Another scan uses the standard settings.
*   `--film-mode` sets the Film Mode of a scan with no saved edit: `color`, `bw`, `slide` or `auto`. `auto` measures it from the scan. Without this flag, such a scan renders as a color negative.
*   `--auto-crop` crops to the picture a scan that has no crop. Use it for scans that show the holder or the light source.
*   `--auto-orient` turns upright a scan that has no rotation of its own. It needs the Auto Orient model: click **Auto Orient** in NegPy once to download it.
*   The exit code is 0 when all files are written, 1 when a file fails and 2 for a bad flag.
*   This command does not change your NegPy library or edits. It works while NegPy is open.

---

## 2. Library and film strip

<!-- panel:library -->
### Library

The **Library** tab (`Ctrl+L`) lists your **rolls**. A roll is a named group of frames, usually one film: a **folder roll** or a **virtual roll**. NegPy never moves, renames or deletes your files.

*   **+**: **Import Folder as a Roll…** makes one roll of a folder and opens it. **Import Subfolders as Rolls…** makes a roll of each subfolder that holds images. Or drop folders here.
*   **Scan New Roll…**: prepares a scan.
*   **Click** a roll to see its facts and a few photos above the list. **Double-click** it (or press Enter) to open it.
*   **⋮** or right-click shows what you can do with a roll now: **Open**, **Unload All…**, **Roll Analysis**, **Rename…**, **Locate Folder…**, **Remove Missing Frames…**, **Save to Folder Roll**, **Restore Removed Frames…**, **Reset Roll…** and **Delete…**. Delete keeps the files and shared edits and forgets the rest; Refresh does not add a deleted folder roll again.
*   **Filter rolls…** (`Ctrl+F`) finds rolls by name, folder or film. **Sort** orders them by name or by date added. **⋮ → Refresh** finds new subfolders and recounts the frames. **⋮ → Discovery Filters…** lists folder names to skip (`export` at first). A filter hides a roll it skips, with its settings kept.

A roll whose folder or frames moved outside NegPy shows **folder missing** or **files missing**. **Locate Folder…** finds the new folder. A folder name that matches your gear ("penf" for "Pen F") opens Roll Settings filled in.

A folder roll holds only the files in its folder. A file you add from another folder stays for this session only.

On the Film Strip, **Save to Folder Roll** makes frames that all come from one folder that folder's roll; its other files show as removed. **Save as Virtual Roll…** keeps exactly these frames, from any folders. Save to Folder Roll also turns a virtual roll of one folder into that folder's roll. The new roll starts with the open roll's settings, card locks and the edits made only in that roll. A frame has one edit in every roll that holds it; right-click → **Edit Independently in This Roll** gives it its own edit in one roll.

<!-- panel:frames -->
### Film Strip

The **Film Strip** shows the open frames in one row. Drag its top edge for larger frames. A double-click opens the **Frame** tab.

The toolbar's **Roll** row holds:

*   The roll's name and count of frames, keepers and rejects.
*   The **filter box**: type part of a file name, or terms such as `film:portra iso:>=400` (below). The search button, or **Enter**, searches the whole library.
*   **Sort**: name, date, scene or frame number.
*   **Sheet filter**: all frames, keepers, hide rejected, unmarked, or **Auto Orient Not Sure**. It is highlighted while it hides frames.
*   **Roll Settings** (the tag): gear and film details for this frame, the selection or the roll.
*   **Apply**: copies chosen settings of this frame to the selection or the roll.
*   **Frames**: **Add Files…**, **Add Folder…**, **Import Roll Notes…**, **Save to Folder Roll**, **Save as Virtual Roll…**, **Update Thumbnails**, **Hot Folder** (loads new files a scanner saves in the newest frame's folder), **Unload…**, **Unload All…** (empties the Film Strip; the roll stays in the Library), **Reset Frames to Defaults…**, **Restore Removed Frames…** and **Film Strip Guide…**.

The grid button opens the **Light Table** (`Shift+G`): the whole roll in rows, for sorting. A click selects a frame; a double-click or `Enter` opens it on **Frame**. The toolbar acts on the selected frames: **Keep**, **Reject**, rotate and flip, **Auto Crop** and **Export**, and the **Selected** menu holds the right-click menu. Its **Frames per Row** slider, `+` and `-`, or `Ctrl` with the wheel change the frame size. `Esc`, a canvas tool or a peek goes back.

#### Filtering

A plain word matches the file name. `field:value` terms match frame data, and a leading `-` excludes:

| Term | Finds |
|---|---|
| `film:portra` | film stock containing "portra" |
| `camera:"Nikon F3"` | quotes for a value with spaces |
| `iso:>=400` | numbers also take `>`, `>=`, `<`, `<=` |
| `date:2024-03` · `shot:>=1998` | file date · capture date |
| `place:tokyo` · `lens:` · `roll:` | other Metadata fields |
| `scene:beach` | frames in a scene |
| `keeper:` · `rejected:` · `edited:` | marked or edited frames |

Terms combine: `film:portra iso:>=400 -rejected:`. Metadata terms match only frames whose Metadata you filled in. **Search by Meaning** (Preferences → ML Models) finds pictures by description, such as "a dog on a beach".

### Marking frames

Right-click a frame, or use the shortcuts, to **Keep** it (a check) or **Reject** it (a cross; the frame dims and batch exports skip it). Your files never change.

A film mark in the top-right corner means the frame prints on the roll average; it is amber when the frame's color is far from that average. A picture mark beside it means the frame keeps its own value on a Roll tab card, so a change to the roll does not reach it; hover it to see which cards. A mark in the bottom-left corner means the frame is built from several files (a stitch, HDR merge, Trichrome or half frame), or a Blend or Single Exposure capture shot it; hover it for the name. An exclamation mark means the file did not open (click to retry); a small amber dot means the thumbnail is out of date.

The right-click menu also copies, pastes and resets settings, applies them to other frames, reanalyzes frames ([§10.4](#104-metering-negative--positive)), puts the selection on the roll average or back on its own measurement, shows the file in its folder, and moves files to the Trash (the edit stays).

### Stitch and HDR

*   **Stitch**: select overlapping shots of one large negative, then right-click → **Stitch Selected Frames**. **Unstitch** separates them again.
*   **HDR** (slides): select a bracket of exposures one stop apart, then right-click → **Merge Exposures (HDR)**. Right-click the merged frame → **Render Exposure** to pick the exposure it shows, or use the **Render Exposure** slider on the Metering card. **Unmerge Exposures** separates them. Bracket both ways around your metered shot.
*   **Merge Frame to TIFF Negative…** saves a stitch as one file ([§10.2](#102-frame-assembly)).

### Scenes

A scene is a group of frames shot in the same light. It gets its own Roll Analysis baseline, so its frames match each other. **Detect Scenes** in Roll Analysis finds these groups for you. To make one yourself, select frames, then right-click → **Scene → Group as Scene…**. The same menu adds and removes frames, runs **Analyze Scene…**, and renames or deletes the scene. **Sort → Scene** groups them in the strip. Scenes need a roll; without one, the **Scene** menu is grayed out.

---

<!-- panel:analysis -->
## 3. Analysis readout

Describes the current frame.

#### Chart

*   **Curve**: the paper's curve, from the negative (across) to the print (up). Steeper means more contrast. **Negative** and **Print** show one histogram each; **Both** shows the two. Hover to follow a tone to its zone.
*   **Waveform**: print brightness across the frame.
*   **Parade**: red, green and blue side by side; a gray subject sits at one height in all three. **Parade Overlay** puts the three on one plot.
*   **Vectorscope**: the print's colors around a center point. A cluster off center is a color cast.

**Log** shows small areas, like clipping.

**Analysis Overlay** (the small frame): the chart on the picture while the card is closed.

#### Clipping

Triangles warn of pure black or pure white in the print. **Clipping Overlay** (the stripes) marks them on the picture. **Zone Highlight** (the marker) shows the hovered zone alone.

#### Zones and zone placement

The **step wedge** under the curve prints 21 gray steps; white marks bracket the steps that still differ. The chart tints the tones outside them. The **zone strip** shows how much of the frame falls in each zone, from 0 (black) to X (white). Double-click it (or press `Shift+Z`) for the **Zone Overlay**, which colors the picture by zone.

Click a zone on the strip, then a spot on the picture, and that spot prints in that zone. One pin sets Print Density; a second also sets ISO-R Grade. **Place Zones** (or Enter) applies it; `Esc` cancels.

#### Readouts

The line under the chart holds the first **Readouts**; its arrow opens the others. Amber warns; hover for details.

**Film Base** (the crosshair): click clear film between frames to set the base the readouts measure from.

*   **Negative**: flat, normal or contrasty, with its density range (Δ).
*   **Midtones**: bright (positive) or dark (negative) frame, in stops.
*   **Black**, **White**: share of the negative printed without detail.
*   **Clipping**: pure black, then pure white, in the print.
*   **Scan clip**: share of each channel at the scanner's maximum; expose the scan lower.
*   **Repair**: share of the picture dust removal rewrote.
*   **Gamut**: share the proof printer cannot print, while proofing.

---

## Basic tab

<!-- panel:basic -->
### Basic: the controls most frames need

The first tab under **Frame**. Each control here is the same one as on its own card, so a change shows in both places.

*   **Auto**: lets NegPy set the brightness and contrast of each frame (Auto Density and Auto Grade together).
*   **Pick WB**: click something in the picture that should be gray, and NegPy corrects the color.
*   **Test Strip**: puts lighter, darker, softer and harder versions around your photo. Click the one you like.
*   **Auto Crop**: finds the edges of the picture and crops to them.
*   **Print Density**: how light or dark the print is. Lower is lighter.
*   **ISO-R Grade**: the contrast. A lower number gives more contrast.
*   **Temperature**: makes the picture warmer or cooler.
*   **Dye Separation**: color strength in the print. 1 is unchanged.
*   **Sharpening**: makes detail crisper.
*   **Print stock**: the paper the picture prints on.

When this tab opens, the Filtration, Tone and Paper Response cards go back to **Global**, so these controls change the whole picture.

---

## 4. Geometry tab

Two cards: **Crop** sets the part of the picture you keep, and **Straighten** turns and levels it. Both hold this frame's own values. Their **Apply to Frames** button copies them to the selection or the whole roll ([§1](#frame-or-roll)).

<!-- panel:autocrop -->
### 4.1 Crop

Choose the part of the picture to keep, by hand or with Auto Crop.

*   **Draw**: drag a crop on the picture. Drag a corner to resize it, the inside to move it, or outside the box to rotate. `Enter` or **Done** keeps the crop, and `Esc` puts back the crop you had before. On a turned or tilted picture, the crop stops at the edge of the scan. The **×** removes a crop you drew. Drawing turns Auto Crop off.
*   **Auto Crop** (also on the Geometry tab's bar): finds the edges of the picture and crops to them. It looks once: when you turn or tilt the picture, the crop goes with it. To look again, turn Auto Crop off and on.
*   **Ratio**: the crop shape, such as `3:2` or `1:1`, turned to fit the frame. **Free** uses the shape NegPy finds, and you can drag one side at a time. **Detect** picks the nearest standard shape.
*   **Guide**: composition lines, such as thirds, while you draw. The rotate button turns them.
*   **Mode** (Auto Crop Settings fold): **Image only** crops to the picture. **Film edge** keeps the whole film with its border and holes.
*   **Crop Offset** and **Rebate Trim** (fold under Mode): move the crop inside (positive) or outside (negative) the found edge, and set how far it cuts into the film border (Image only). 0% stops at the film edge and 100% at the picture edge; above 100% cuts into the picture to remove a white border.
*   **Square First**: straightens the frame to its film edges before Auto Crop crops it.
*   **Orient After Crop**: turns the picture upright after Auto Crop crops it. A frame you rotated stays as it is.
*   **Crop All Frames** (Image only): crops every frame together. Clear frames help unclear ones, and crops you drew stay.

Auto Crop needs the scanner light or holder to be the brightest part of the scan. It leaves a frame alone when the picture is as bright as the light, or when the next frame fills a large part of one side. Crop such a frame by hand, or use **Film edge** and trim in.

<!-- panel:geometry -->
### 4.2 Straighten

Turn the picture and make it level.

*   **Rotate** and **Flip**: turn the picture a quarter turn, or mirror it. The toolbar has **Rotate**, and the **⋯** menu has both.
*   **Auto Orient**: turns the picture, or all selected frames, upright in quarter turns. A picture with no clear way up stays as it is; **Auto Orient Not Sure** in the Sheet filter shows just those frames. **Auto Orient Roll** ([§10.1](#101-setup)) turns every frame.
*   **Level**: draw a line along the horizon or a vertical edge, and the picture turns to make it level.
*   **Square to Film** (also on the Geometry tab's bar): lines the picture up with the edges of the film. It ignores what is in the picture, so a photo taken at a tilt stays tilted.
*   **Fine Rotation**: turns the picture by small amounts. Positive is clockwise. A crop you drew shrinks to stay inside the scan, also with Tilt and Swing. It grows back when you turn back, until you close NegPy.
*   **Tilt** and **Swing** (fold): straighten a building shot from below (Tilt) or a wall shot from one side (Swing). **Draw Lines** sets both from lines along the four film edges.
*   **Crop Empty Corners**: crops away the empty corners that rotation, Tilt and Swing leave.

NegPy also turns each new photo upright once, when you first load it. NegPy remembers the result and uses it whenever you open or export the photo. This does not count as an edit, so the photo keeps following your defaults. A photo you edited or turned stays as it is. To stop this, turn off **Auto Orient New Photos** in Preferences → ML Models.

Auto Orient needs a small model (43 MB). NegPy offers the download the first time it needs the model. Preferences → ML Models also has a **Lite** model: a smaller download (10 MB) and faster on most computers, but not sure about a few more photos.

Crop before a large Tilt or Swing, or the film border can come into view and darken the print. Lens distortion is fixed in **Optics** ([§10.7](#107-optics)).

---

## 5. Exposure tab

These four cards set the brightness, contrast and color of the print.

<!-- panel:tone -->
### 5.1 Tone: brightness and contrast

How light or dark the print is, and how much contrast it has.

*   **Print Density**: how light or dark the print is (the darkroom's exposure time). Lower is lighter.
*   **ISO-R Grade**: contrast (the darkroom's paper grade). A lower number gives more contrast; about 110 is normal.
*   **Auto** (the wand, also on the Exposure tab's bar): **Auto Density** and **Auto Grade** set brightness and contrast for each frame, so a roll prints evenly. A slider then shows the automatic value: move it to adjust, double-click it to go back. Right-click the wand to turn both on or off. The Auto menu also has:
    *   **Set Targets…**: the brightness and contrast Auto aims for.
    *   **Bake Auto Density/Grade**: keeps this frame's automatic values and turns Auto off for it.
    *   **Hold Black**: when you lighten the shadows, the deepest blacks stay black.
*   **Test Strip** (`Shift+T`): versions around your photo, darker toward the bottom and with more contrast toward the right. Click one to move there, then press **Keep**.
*   **Shadows Density** / **Highlights Density** (fold under Print Density): darken or lighten only the shadows or the highlights.
*   **Shadows Grade** / **Highlights Grade** (fold under ISO-R Grade): contrast in the shadows or the highlights only.
*   **White Point** / **Black Point**: how early the bright parts reach white and the dark parts reach black. Higher makes that end lighter; lower makes it darker.
*   **Printing Aids** (fold):
    *   **Preflash**: brings back detail in the brightest areas.
    *   **Diffusion**: a soft glow; dark areas spread into bright ones.
    *   **Contrast Mask**: opens up large dark areas and holds back large bright ones, and keeps fine detail. In the darkroom, a printer gets this with a soft, blurred mask placed on the negative. In digital printing, Fujifilm Frontier scanners get a similar effect with HyperTone. Areas far from mid-gray change most, so a low-contrast frame changes little.
*   **Global / R / G / B**: R, G or B applies the grades and the points to one color only, for a cast that differs between shadows and highlights.

<!-- panel:color -->
### 5.2 Filtration: color balance

Corrects the color of the print, as the color filters of a darkroom enlarger do. **Global / Shadows / Highlights** applies the color controls to the whole picture, or mostly to its dark or bright parts.

*   **Pick WB**: click something in the picture that should be gray, and NegPy corrects the color to make it gray.
*   **Temperature**: makes the picture warmer or cooler.
*   **Cyan / Magenta / Yellow**: shift the color between cyan and red, magenta and green, or yellow and blue.
*   **Ring-around** (`Shift+F`): puts six slightly different colors around your photo. Click the one that looks right, then press **Keep**. It can change the whole photo, or mostly its shadows or highlights.
*   **Cast Removal**: removes a color cast that differs between the dark and bright parts of the picture. It starts at 0.5 (half) on color negatives and at 0 on slides. Leaves, sky and water do not count as gray, so they keep their color.
*   **Filter**: a colored filter, as on the camera lens for black-and-white film. It shows only on a color negative or color slide in B&W, and replaces the controls above. Each filter darkens the colors opposite to its own. Yellow #8, Deep Yellow #15, Orange #21 and Red #25 make a blue sky darker, step by step. Red also makes leaves dark and skin pale. Yellow-Green #11 and Green #58 make leaves lighter and skin darker. None gives the look of a normal black-and-white film.

<!-- panel:paper -->
### 5.3 Paper Response: the paper

The paper the picture prints on, and how it turns light into tones from black to white.

*   **Print stock**: the paper. A real paper sets the contrast curve and the colors from its maker's data. **Digital (Adobe RGB)**, the default, is an ideal paper. **Digital (Pakon)** has the colors of a Pakon lab scanner. **Digital (Frontier)** has the colors and the contrast curve of a Fujifilm Frontier lab scan. **Digital (Nikon Scan)** has those of Nikon Scan, the software of the Nikon Coolscan film scanners.
*   **Paper Test Strip** (the striped button): prints your photo on every paper, in the groups of the Print stock list. Click a paper to use it, then press **Keep**. A double-click does both.
*   **Dye Separation**: color strength in the print. 1 is unchanged. **Separation Damping** puts more of the change on dull colors and less on strong ones. **Chroma** on the Look tab changes all colors evenly instead.
*   **Paper White**: shows the white of real paper, a little darker than pure white.
*   **Paper Black**: shows the black of real paper, a little lighter than pure black.
*   **Curve Shape** (fold):
    *   **Snap**: midtone contrast. Black and white do not move.
    *   **Toe**: shapes how the shadows reach black. Positive makes the change softer and opens the shadows, negative makes it harder. Black does not move.
    *   **Shoulder**: shapes how the highlights reach white. Positive makes the change softer, negative makes it harder and can lose detail. White does not move.
*   **Global / R / G / B**: R, G or B applies the curve controls to one color layer.

<!-- panel:local -->
### 5.4 Dodge & Burn: lighten or darken areas

Draw a shape, then make only that area lighter (dodge) or darker (burn). A slide does not use this card, but its masks stay.

*   **Draw**: click to place points. Double-click, press Enter or click near the start to close the shape. Drag a point to move it, click a "+" on an edge to add one, and right-click a point to delete it.
*   **Oval**: drag out an oval. Its handles move, stretch and turn it.
*   **Card**: a burn that fades out, like a card moved over the paper. Drag from the full-strength edge (solid line) to where it ends (dashed line).
*   **Mask list**: click a mask to select it. Its icons turn it on or off, invert it (act everywhere except inside it), show its outline or delete it. The controls for the selected mask show under the list.
*   **Burn**: positive darkens the area, negative lightens it. The unit is stops: +1 doubles the light.
*   **Feather**: how soft the edge is.
*   **Grade**: contrast inside the mask. Negative gives more contrast.
*   **Flash**: brings back detail in bright areas inside the mask, like Preflash.
*   **Filtration** (fold): **Cyan**, **Magenta** and **Yellow** change the color inside the mask only, on top of the Filtration card. Add Yellow to warm a blue shadow. Black and white does not use it.
*   **Tone Limit**: **Highlights** or **Shadows** makes the mask act only on tones lighter or darker than **Tone Zone** (0 is black, V middle gray, X white). A sky burn then stops at the skyline. **Tone Softness** sets how gradually it starts.

**Printing Notes** (`Shift+N`) marks the masks on the picture with their numbers and values, as a printer's notes do.

---

## 6. Look tab

<!-- panel:lab -->
### 6.1 Lab: color and detail

The adjustments a lab scanner makes after the print.

*   **Chroma**: color strength. 1 is unchanged, 0 is black and white.
*   **Skin Protection**: keeps skin tones from getting too strong in color.
*   **Chroma Denoise**: removes colored speckles. Film grain stays. It is on at 2.5 for color film.
*   **Sharpening**: sharpens detail without colored edges. Its fold holds **Method** (Unsharp Mask makes edges crisper; Deconvolution undoes the scanner's blur), **Radius** (the size of the detail, in exported pixels; judge it in **Export Size** or with the **Grain Focuser**) and **Masking** (sharpen only edges, so sky and skin stay smooth).
*   **Auto Masking** (the wand beside Method, also on the tab header): sets Masking from the grain of each frame. Masking shows the value in use, and a drag moves it up or down from there. An export measures the grain again at its own size.
*   **CLAHE**: local contrast, to bring out detail. Strong values can look unnatural.
*   **Grain Reduction**: smooths the film grain and keeps edges. It measures the grain of each scan, so one value fits any film or scanner. Zoom to 100% to see it. With GPU Acceleration off, use **Export Size** or the **Grain Focuser**. It is off at 0.
*   **Glow** (Effects fold): a soft glow around bright areas, like the soft focus of a minilab scanner.
*   **Halation** (Effects fold): a red glow around bright areas, as some films give.

<!-- panel:altproc -->
### 6.2 Alternative Processes

Historic print processes for B&W negatives. Other film does not show this card. Pick **None**, **Lith**, **Cyanotype** or **Sabattier**, and only that process's controls show.

#### Lith

Creamy, warm highlights and hard, deep blacks. The print stock on Paper Response sets the color. Only the Selenium and Gold toners work on a lith print.

*   **Exposure**: more gives warmer, more colorful highlights and softer tones.
*   **Snatch Point**: when the print leaves the developer. Higher gives deeper, colder blacks.
*   **Abruptness**: how suddenly the shadows turn black.

#### Cyanotype

A blue print with green highlights. Toners do not work on it; use Bleach and Tannin.

*   **Sensitizer**: **Classic** gives a light blue with green highlights. **New** gives deeper, cleaner blues.
*   **Exposure**: more makes the print bluer.
*   **Exposure Scale**: contrast. A shorter scale gives more contrast.
*   **Bleach**: removes blue, highlights first.
*   **Tannin**: turns bleached areas brown. Use Bleach first for a full brown.

#### Sabattier

A flash of light during development. The light tones reverse toward gray, and thin light lines (Mackie lines) appear along edges between dark and light.

*   **Strength**: the length of the flash. Above 1 the light tones reverse.
*   **Re-exposure**: where the reversal starts. Darker tones stay as they are.
*   **Agitation**: less agitation gives wider Mackie lines.

---

<!-- panel:toning -->
### 6.3 Toning

Toners are chemical baths that change the color of a B&W print. Split Toning adds color to any print.

**Chemical Toning** (B&W negatives and B&W slides) acts in the order shown:

*   **Selenium**: deeper, cooler blacks.
*   **Sepia**: warm brown, from the highlights down.
*   **Gold**: blue-black. Over sepia, it gives orange-red highlights.
*   **Iron Blue**: blue shadows and navy blacks.
*   **Copper**: pink to brick red. Blacks get weaker.
*   **Vanadium**: green midtones and highlights. Blacks stay black.

On a lith print only Selenium and Gold work. On a cyanotype no toner works.

**Split Toning** (all prints): **Shadow Strength** and **Highlight Strength** add color to the shadows and the highlights. **Shadow Hue** and **Highlight Hue** pick the color, and show once the strength is above 0.

---

## 7. Finish tab

<!-- panel:retouch -->
### 7.1 Retouch: dust, hairs, scratches

Removes dust, hairs and scratches. Each repair is rebuilt from the clean film around it.

*   **Overlay**: **Marked** shows what dust removal found, stronger where ICE changed more. **IR** shows the scan's infrared channel.
*   **Optical Removal** (also on the Finish tab's bar): finds dust and hairs by itself. **Spot Threshold** and **Hair Threshold**: lower finds more but can remove real detail; 1 is off. **Size**: the largest dust to remove. To protect an area, right-drag over it or right-click a mark; the cursor button skips the right-click menu.
*   **IR Removal** (scans with an infrared channel, also on the Finish tab's bar): finds dust in infrared, where the picture does not show. It starts on for new Coolscan scans, except Kodachrome. B&W is skipped: its picture shows in infrared too. It reads 4-channel TIFF and DNG scans, or an `_IR` TIFF or camera RAW beside the scan.
*   **Method** (16-bit color TIFF): **ICE** cleans like Nikon Scan. On other scanners, compare it with Standard. On Kodachrome it can erase fine detail. NegPy's own **Standard** skips Kodachrome.
*   **ICE Threshold**: lower cleans fainter dust; higher keeps more grain. **Fine ICE** rebuilds nearly the whole photo. **IR Threshold** (Standard): lower finds more.
*   **Heal**: click a mark, or paint over a hair or scratch, to repair it. NegPy rebuilds the area under the brush from matching film nearby, grain included. Keep the brush close to the defect.
*   **Scratch**: click points along a scratch or hair, then press Enter.
*   **Line**: click once on a long straight scratch, and NegPy finds and repairs the whole line. **Line Sensitivity**: lower finds fainter lines.
*   **Brush Size**: also `Alt`+scroll on the picture.
*   **Clone**: copies film from another area over a defect Heal cannot fix. The first click (or `Alt`-click) picks the source; then paint. **Set Source** picks a new one. **Match Tone** takes the brightness and color around the defect. **Strength** sets how much it covers, **Feather** how soft its edge is.
*   **Undo Last** and **Clear All** remove manual repairs. With a retouch tool on, point at one and press `Delete` or `Backspace`, or right-click it, to delete it.

<!-- panel:finish -->
### 7.2 Finishing: vignette, carrier, border

How the print is presented. The other sliders of each effect show once its first slider is not 0.

*   **Vignette**: **Burn** darkens (positive) or lightens (negative) the edges. **Size** sets how far it reaches. **Roundness** goes from round (0) to the shape of the print (1).
*   **Filed Carrier**: **Width** draws a rough black frame around the picture, as a darkroom negative carrier that was filed wider does. **Roughness**, **Flare** (a gray glow outside the frame) and **Corners** shape it.
*   **Border**: **Width** puts a mat around the print. **Bottom Weight** makes the bottom wider, as on a framing mat. **Color**: **Paper White** matches the paper, **Custom** uses a color you pick.

<!-- panel:phone_preview -->
### 7.3 Roll Notes

Shows what the roll file says about the shot. It shows below the tabs of the Frame tab when the roll has roll notes (§10.9).

*   **Frame**: the roll file's frame for this scan. Pick another frame when the scan matched the wrong one, or **None**.
*   Under it are the shutter speed, aperture, ISO and exposure compensation.
*   **Load Metering Points**: pins the spots you metered on their planned zones (§3). Drag a pin that misses its subject.
*   The phone picture lets you compare the print with the scene. The numbered marks are the metered spots. Drag the bar above the panel to make the picture larger.

---

## 8. Favorites and Presets

Two cards on **Frame › Basic**, under the main controls.

<!-- panel:favourites -->
### Favorites

The sliders you use most, in one place. They are the same controls as on their own cards.

*   **Edit Favorites** (the sliders icon on the card's header): turn sliders on at the left, drag them into order on the right, then click **Apply**.

<!-- panel:presets -->
### Presets

Saved settings you can apply to other frames.

*   **Apply…** (or double-click a preset): applies the selected preset to this frame, the selected frames or the whole roll. With no frame open, it sets only the settings that carry onto the next file you open.
*   **Save…**: choose which of the current settings to keep as a new preset. With no frame open, it keeps the settings that carry onto the next file you open. A preset can hold the Crop and Optics settings with the Flat Field profile, but never one frame's crop, rotation or flips.
*   **Pen** and **Trash**: edit or delete the selected preset.

---

## 9. History tab

<!-- panel:work_prints -->
### Work prints

A **work print** is a version of this frame that you keep under a name, like the test prints on the way to the final one.

*   **Save Work Print…** (`Ctrl+Shift+S`) keeps the current edit.
*   **Click** a work print to use it. `Ctrl+Z` goes back.
*   **⋮** or right-click: **Compare With This Version**, **Export This Version…**, **Rename…** or **Delete…**. **Compare With This Version** opens **Before / After** with the work print on the left.
*   **Load Metadata** (off at first): also restores the metadata saved with the work print.

<!-- panel:edit_history -->
### Edit history

Every change you made, newest on top (the last 100). **Now** marks the current state; after an undo, later steps show as **Undone** until your next edit. Click a step to go back to it. **⋮** or right-click → **Export This Version…** exports a past state. **Compare With This Step** opens **Before / After** with that step on the left, on your current crop. Press `\` to close it.

---

## 10. Roll tab

These cards hold what the frames of a roll share: the film, how it was scanned and the roll's measurements. Each card has the Frame | Roll choice ([§1](#frame-or-roll)). The line above the cards names the cards this frame keeps for itself. A closed card says what it holds, such as **Off** or **Half Frame**.

<!-- panel:film -->
### 10.1 Setup

What the film is and how you scanned it. These choices decide which cards and controls show.

*   **Color / B&W / Slide**: color negative (C-41), a black-and-white print, or slide (E-6 and similar). B&W prints any negative in black and white. On a color negative, the Filtration card then gives a contrast Filter.
*   **Positive** (Slide only): for a file that is already a positive, such as a scanned print or another app's export. NegPy then skips inversion and metering. A Slide of a scanned or finished file (TIFF, JPEG, JXL, scanner DNG, Pakon, Noritsu, Coolscan, Flextight), or an HDR merge or stitch of them, starts Positive. For a faded scan, use the Fade Restoration card.
*   **B&W Slide** (Slide only): renders the slide in black and white, for B&W reversal film such as Scala. A color slide then gets the Filter.
*   **Encoding** (Positive TIFF): how the samples encode light. **Auto** reads the file's ICC profile, else takes linear above 8 bits and sRGB at 8 bits. **Linear** is a scanner's linear output, such as Nikon Scan with color management off. **2.2** is a 2.2 gamma in Adobe RGB primaries. Pick Linear or 2.2 to match the scanner software.
*   **Scanned With** (fold): how you scanned this frame.
*   **Camera / Film Scanner**: what you scanned this frame with, read from the file until you pick one. A pick also sets the Scan tab's scanner. With no frame open, it sets the next scan.
*   **White Light / Narrowband Light** (not for a B&W negative): the light behind the negative, such as a lightbox (white) or a Scanlight (narrowband). A pick also applies to new files.
*   **White Balance** (camera): **Camera WB** uses the camera's white balance. **Linear RAW** decodes neutral, for narrowband light. Camera and Light set it.
*   **Use on Whole Roll**: gives the whole roll this frame's choices.
*   **Auto Orient Roll**: turns every frame upright (§4.2).

Each frame keeps its own choices, so a roll can mix camera and film scanner frames. A pick changes the selected frames and keeps a print stock you picked.

A camera shows Raw Decode and Optics. Narrowband light also shows Trichrome and Calibration.

<!-- panel:assembly -->
### 10.2 Frame Assembly

How files become frames. Each roll keeps its own settings here.

#### Trichrome

For a camera with narrowband light that takes three shots of each frame: red, green and blue.

*   **Trichrome Mode**: joins the three shots into one color frame. Shots are grouped by capture time (or file name), so take each frame's three shots one after another. Shots that do not group stay separate.
*   **Merge Exposures (Trichrome)** (the joining arrows, or right-click): select a frame's three shots to join them. NegPy finds which shot is red, green and blue.
*   **Edit Trichrome…**: pick the three shots of the current frame by hand. **Align Channels** lines them up to remove color fringes. **Split Trichrome** (the parting arrows, or right-click) separates them again.
*   **Merge Frame to TIFF Negative…** (right-click): saves a triplet or a stitch as one TIFF beside its first source file, with its edit. An option moves the source files to the Trash.

#### Half Frame

**Half Frame Mode** splits each scan into two frames, for half-frame cameras. Each half has its own edit. Each roll keeps its own setting. With no roll open, it applies to frames in no roll until **Unload All**, and **Reopen your last session** keeps it. It is grayed while a frame from a roll is loaded, because that frame follows its own roll.

*   **Adjust…**: drag the white box to crop and the orange line to set the split. **Split direction** and **Cut Thickness** set the gap, **Auto-detect** finds them again, and **Apply** saves to this frame, the selection or all frames.
*   **Detect All**: finds the splits on every scan again.
*   **Unsplit** (on a split frame): makes it one frame again and deletes both halves' edits.

Right-click a half for **Adjust Split for This Frame…** and **Reset Split to Roll Default**. Turning Half Frame off keeps edited halves side by side as a **diptych**; turn it on again to edit them.

<!-- panel:baseline -->
### 10.3 Roll Analysis

Measures the whole roll once and shares the result, so the frames of one film print alike. NegPy measures the roll and each scene as frames arrive, and again after a crop or Metering change. No frame uses a baseline until you turn on an average.

*   **Use Average**: right-click any of the three to turn every average on or off. **Luma** uses the roll's black and white points, **Color** the roll's color balance, and **Cast** (color negatives) the roll's gray balance for Cast Removal. With Cast on, a frame shot under a different light keeps some of that light, as on a Frontier print. A magenta cast stays, a warm or green cast stays in part, and a blue cast goes. With Luma and Color on, the roll prints evenly; with both off, each frame is measured on its own.
*   **Baseline** (line under the averages): says where the baseline came from (roll, scene or frame). It warns when there is none, when it is out of date, or when this frame's color is far from the average.
*   **Analyze Roll**: measures every visible frame outside a scene, saves the average as the roll's baseline and turns the averages on for the roll and its new frames. It first crops the frames that wait for Auto Crop. Frames far from the rest are left out and keep their own.
*   **Other Baseline** (fold): **Use This Frame** makes this frame's own measurement the roll's baseline; Cast turns off. **Another roll** takes another roll's saved baseline.
*   **Scenes**: groups of frames with their own baseline ([Scenes](#scenes)). Click a scene to select its frames. Its **⋮** menu has **Analyze Scene…**, **Rename Scene…** and **Delete Scene…**.
*   **Detect**: finds the groups of frames under another light than the roll and shows them on the Light Table. Each group waits under your scenes. To change a group, drag frames onto another group, or onto a frame with no scene to leave them out; right-click › **Scene** does the same. Give it a name, then **Accept** it as a scene with its own baseline, or **Discard** it.

<!-- panel:process -->
### 10.4 Metering: negative → positive

To turn a negative into a positive, NegPy measures its darkest and brightest parts (the black and white points) and the color of the film. These controls set what it measures.

*   **Measure Alone**: takes this frame, or each selected frame, off the roll or scene average and measures it on its own, from its current crop.
*   **Draw Region**: draw an area, and NegPy measures only that area. Double-click inside or press `Enter` to confirm, and `Esc` puts back the region you had before. **×** clears it.
*   **Analysis Buffer**: ignores a border around the frame when measuring, so film edges and holders do not count.
*   **Clipping**: how much of the print is pure black or pure white.
*   **Lock Bounds**: keeps this frame's black and white points, even when the crop or Roll Analysis changes.
*   **Luma Range Clip** (fold): how tightly black and white are set. Positive gives more contrast, for dense or foggy negatives. Negative keeps more shadow and highlight detail.
*   **Color Clip** (fold): how tightly the color balance is set.
*   **Dmin** / **Dmax** (Pick by Hand fold): for a frame that NegPy measures badly. Click **Dmin**, then the film base or the deepest shadow, to set the black point. Click **Dmax**, then the brightest highlight, to set the white point. Each **×** clears its own point. Both are off while the frame prints on the roll average.

A **slide** needs no inversion: the tone controls shape the picture directly. Auto Density and Auto Grade start off; turn them on for a faded slide. On a slide, Draw Region sets the area that Estimate, Remove Stain, Cast Removal, Auto Density and Auto Grade measure. Draw it before you click Estimate. In Lightroom terms, Exposure is Print Density (lower is brighter), Contrast is ISO-R Grade, and Shadows and Highlights are Shadows and Highlights Density.

<!-- panel:fade -->
### 10.5 Fade Restoration: faded slides

Gives a faded slide its dye layers back. The card shows only for slides.

*   **Estimate**: sets Gray Mix and the Survivals.
*   **Restore Range** (icon beside Estimate): on, sets Red Survival from the frame's range; Estimate keeps it.
*   **Red Survival**: how much red dye is left. Lower it until contrast returns. With Restore Range on, Restore Range keeps your change each time it sets Red again.
*   **Green Survival** / **Blue Survival**: the same, measured against red.
*   **Remove Stain**: whitens yellowed clear areas and estimates again. Turn it on when Estimate suggests it.
*   **Gray Mix**: changes which grays Estimate trusts. Drag it if colors look off.
*   **Crossover**: removes a color shift between shadows and highlights. Drag it on each frame, or share one frame's with Share Crossover.

The Roll group at the end of the card acts on every frame of the roll:

*   **Estimate Roll**: reads every slide on the roll, or the selected ones, and gives every frame the same Survivals and Restore Range. Slides that read differently, such as indoor light, are left out of the reading but still take the result. Each frame keeps its own Crossover.
*   **Share Crossover**: measures the crossover on this frame and gives it to every frame, at this frame's strength. Use a frame with clear grays in light and dark areas, such as a road and white clothes. The roll hint can suggest one.

<!-- panel:demosaic -->
### 10.6 Raw Decode

How a camera RAW file is turned into pixels. Shown for a camera.

*   **Preview** / **Export**: the demosaic method, which fills in the colors each sensor pixel cannot see. **Auto** is fast on screen and uses **NegPy** for export. **NegPy** is made for film scans and gives cleaner grain color. **VNG** is smooth and **PPG** fast. **DCB** and **DHT** keep more fine detail but can turn grain into patterns. **AAHD** softens edges. Only the methods in your LibRaw build are listed.
*   **Recovery** (slides): rebuilds blown highlights in a camera RAW. **Blend** suits sun and sky. **Reconstruct** is stronger but can get the color wrong. A new film scanner frame starts with Recovery off. A warning shows under Recovery when the frame has clipped highlights, which can turn pink.

<!-- panel:optics -->
### 10.7 Optics

Corrections for the lens and the light, the same for every frame you scan with this setup. Shown for a camera.

#### Lens Correction

*   **Embedded**: uses the file's own lens correction (DNG, Sony ARW, Panasonic RW2). **Distortion** straightens curved lines and **CA** removes color fringes. Set it before you crop or retouch.
*   **Distortion Correction**: straightens lines that bow out (positive) or in (negative). Use the film edge as a straight guide.

#### Flat Field Correction: even out the light

Removes uneven light, such as darker corners, with a shot of the bare light source.

*   **Profile**: **+** saves a shot of the bare light as a named profile. The trash button deletes it, and every frame that uses it loses its correction.
*   **Apply Flat Field**: applies the selected profile to this roll.
*   **Check Flat Field**: shows how well the profile evens out its own shot. Even gray is good; a band or patch shows where it is off.

A frame keeps its own profile unless it follows its roll, so each light and film format can have one. A new camera frame, or a camera frame whose profile is missing, takes the last profile you chose on a camera frame. A new film scanner frame starts with no Optics corrections. With Film Scanner set, this card shows only on a frame that holds one.

<!-- panel:sensor -->
### 10.8 Calibration: colors from your scanning setup

Corrects color errors that come from your light, camera and film.

**Sensor Crosstalk Profile** (a Single Exposure under narrowband light, Linear RAW): removes the color that leaks between the sensor's channels. Run **Roll Analysis** again after a change.

*   **Profile**: the sensor crosstalk profile. Your own `.toml` profiles go in `<Documents>/NegPy/sensor/`.
*   **Method**: **Two-Scale** (default) removes the leak with no speckle. **Linear** is exact, but strong colors can speckle. **Density** has no speckle, but dulls strong colors a little.
*   **Calibrate**: makes a profile from three shots of the bare light (red, green, blue), from files or a tethered camera (see CAMERA_SCANNING.md).

**Crosstalk** (color film): film dyes, light and sensor mix the colors a little, and a matrix separates them. Run **Roll Analysis** again after a change.

*   **Matrix**: the matrices for this film type. An *(approx)* matrix comes from a data sheet. Your own `.toml` files go in `<Documents>/NegPy/crosstalk/` (see CROSSTALK.md). The slider button opens the editor; **+** makes a new matrix. No slide matrix comes with NegPy.
*   **Strength**: how strongly the matrix applies.
*   The swatch button opens **Measure from Chart** (color negatives): it measures a matrix from a ColorChecker 24, SpyderCheckr 24 or DKC-Pro shot on the film. Drag the four dots onto the corner patches.

**Hue Trim** (camera with narrowband light): turns all hues, for a light that makes yellows orange or greens olive. Keep 0 for white light. Unlike the sensor profile, it also works on slides.

<!-- panel:nfr_roll -->
### 10.9 Roll Notes

Links the roll to an [NFR](https://github.com/MatthiasToberer/nfr-format) (Negative Film Roll) file of version 1, the open format that film logging apps such as Negativicer write. Camera, lens, film, development, exposure, date and GPS position then fill the empty Metadata fields of each frame.

*   **Import…**: picks the `.nfr` or `.nfr.json` file, or an older `.negativicer` file. Load the scans of the roll first.
*   The line at the top names the file and counts the scans that found a frame.
*   **Match by**: how a scan finds its frame. **File Number** takes the number at the end of the file name. **Order** takes the order of the file names. **Automatic** tries the number first, then the order. Use **Order** when the names end in a camera counter.
*   **First frame**: the frame of the first scan, for **Order**. Set it when the roll starts with frames you did not scan.
*   **Measured Shutter Speeds**: adds the camera's measured shutter speed, when the file has one, to each exposure.
*   **Remove Notes…**: unlinks the roll and clears the values that the notes filled. Values that you typed stay.

---

## 11. Metadata tab

Details about how you took and developed the picture: camera, lens, film and process. NegPy writes them into every export, so photo apps such as Lightroom show your film gear, not your scanner.

A summary of the frame's metadata is at the top. Under it, **Fields** holds the cards that you fill in. **Presets** and **My Gear** hold what you save for later. The cards apply to the whole roll at first ([§1](#frame-or-roll)); the frame number is always per frame.

<!-- panel:metadata_gear -->
### Film and Gear

*   **Camera / Lens / Film stock**: pick from your own gear (the **My Gear** tab). **Other…** opens the full built-in catalog.
*   **Film format**: the film size, such as `35mm`, `120` or `4×5`. A film stock fills it in.

<!-- panel:metadata_capture -->
### Shot

*   **Frame**: the frame number. File names can use it (`{{ frame }}`). When it is empty, a file named like `Roll001_Frame012` gives frame 12.
*   **Sequence…**: numbers the selected frames, or the whole roll, in film order. Set the start, the step and the direction; **Skip Rejected Frames** leaves rejects out.
*   **Date**: when you took the picture, as `1998`, `1998-07`, `1998-07-14` or `1998-07-14 16:30`.
*   **Place**: the pin button opens a map. You can also paste coordinates or a map link. The map uses OpenStreetMap.
*   **Time zone**: where the clock of the capture was set. Empty takes the zone of the place, shown in the field. Type a zone such as `Europe/Berlin` to choose another. The export writes the UTC offset for the capture date, so photo apps sort the frame with photos from a phone.
*   **Assign Capture Times** (clock button): gives the selected frames, or the whole roll, a day, a time in film order, a time zone and a place. The times can come from photos that you took with your phone on the same day.
*   **Exposure**: the shutter speed, aperture, ISO and exposure bias, if you know them, such as `1/125s f/2.8 ISO 400 -1/3ev`. A bias is stops before `ev`, and sums like `1+2/3ev` add up.

<!-- panel:assign_capture_times -->
### Assign Capture Times

Gives each frame a day, time, time zone and place, so photo apps sort the frames beside your phone photos.

*   **Selected Frames** or **Whole Roll**: the frames that **Apply** writes. The others show dimmed but still count.
*   **Frames and Photos** or **Compare**: edit the frames, or compare each phone photo with the frames around it, large.
*   **Forward** or **Reverse**: use **Reverse** when the scanner fed the film last frame first.
*   **Photos in B&W**: your phone photos in black and white, like the film.
*   **Film Strip**: the frames in film order. Click a photo under **Reference Photos**, then the **+** between the two frames that you took it between, or drag it there. A photo goes only after older photos and before newer ones. **Frame Size** sets the frame height.
*   Select a photo in the strip to **Move** it or **Remove from Strip**. Click a line to split the roll where you stopped shooting.
*   **Compare**: the photo between two frames, large. The arrow keys, **Earlier Gap** and **Later Gap** move it. **Place Here** or `Enter` puts it there and shows the next photo, or takes a placed photo out. **Skip** leaves it out.
*   `Space` or a double-click shows a picture large; the arrow keys step along the strip.
*   Click a frame to edit it. A value set on a frame also applies to the next frames in its segment, up to a frame with its own value. **×** removes it.
*   **Time**: a time for this frame only. **Day** and **Time step** time the frames with no photo nearby.
*   **Place** and **Time zone**: a chosen value wins. Else a frame keeps its place, or takes the place and zone of the nearest photo.
*   **Add Photos…**: adds phone photos (HEIC or JPEG), or drop them on the dialog. **Remove Photo** takes the selected photo out.
*   **Preview**: each frame's time, place and source. **With Phone Photos** adds your photos in the order that photo apps sort them.

A red message blocks **Apply**: set the missing day, or check the photos and direction. Undo takes back an **Apply** in one step.

<!-- panel:metadata_process -->
### Development

How the film was developed.

*   **Saved process**: a recipe from My Gear that fills the fields below. Typing over a field unlinks it.
*   **Developer** and **Dilution**: for example `D-76` and `1+1`.
*   **Push / Pull**: from `Push +3` to `Pull -3`.
*   **Time** and **Temperature**: time as `9:30` or in minutes, temperature in °C.

<!-- panel:metadata_scanning -->
### Scanning

*   **Saved setup**: a scanning setup from My Gear.
*   **Scanning**: how you scanned, or notes.
*   **Roll**: the roll name. File names can use it (`{{ roll }}`). A camera or film scanner scan can fill it in. When it is empty, a file named like `Roll001_Frame012` gives the roll `Roll001`. If the file name has another shape, `{{ roll }}` takes the name of the Library roll.

<!-- panel:metadata_preview -->
### Metadata Preview

The card at the top sums up what goes into the exported file, and names what is not set.

*   **All Fields**: shows every field that the export writes.
*   **Apply to Roll**: gives the whole roll this frame's gear, development and scanning values. It shows only while they differ from the roll. The date, place and exposure stay with the frame.
*   **Infer from Folder Name** (⋮ menu): fills empty fields (camera, film, ISO, date) from the folder name.
*   **Description…** (⋮ menu): picks the fields that make up the image description (camera, lens, film and ISO at first).
*   **Protect Original Metadata** (⋮ menu): exports the source file's own metadata unchanged instead.

Camera, lens and film go into the standard EXIF fields, and your scanner into NegPy's own XMP fields. A star rating set in the camera carries over.

<!-- panel:gear_items -->
### My Gear

Your gear list, used by every gear picker. **Category** picks **Cameras**, **Lenses**, **Film Stocks**, **Processes** (development recipes) or **Scan Setups**. It is saved in `~/NegPy/gear/`.

*   **+**: copy an item from the built-in catalog, or **Add Custom** to type one in.
*   **Catalog**: also show the built-in models.
*   **Copy / Trash**: duplicate or delete the selected item. Built-in items cannot be deleted.

<!-- panel:gear_presets -->
### Presets

Saved sets of metadata, such as one camera, lens and film. They are saved in `~/NegPy/presets/metadata/`.

*   **Apply to This Frame**: writes the preset's fields onto this frame; other fields stay.
*   **+**: saves the current frame's metadata under a name.
*   **⋮** or right-click a preset: apply, duplicate, edit or delete it.
*   **Details**: edit the preset's fields. **Notes** is free text.

A film stock sets the format, so set a format such as `6×7` after the stock.

---

## 12. Export tab

The card at the top holds the **Export** button, whichever sub-tab is open. Below it, **File** holds the output settings and **Proof** the soft proof. The two icon tabs are **Presets** and **Alongside Exports**.

### Output intent

*   **Print** (default): the picture as you see it.
*   **Flat**: a flat, low-contrast master for editing in another app. It skips the print look and the effects, but keeps a color Print stock's dye color, and writes a 16-bit file. **Preview Flat** shows it on the canvas and keeps it there while you edit. It does not change the export. In a roll, run **Roll Analysis** first so the masters match. Without a roll, NegPy measures each frame on its own, so the masters can differ.
*   **Linear**: the raw scan data before NegPy's processing, as a 16-bit TIFF or JPEG XL, for a raw workflow in another app. It reads camera RAW, LinearRaw DNG, Coolscan NEF, Flextight, Noritsu and Pakon files and TIFF scans. Options for infrared, white balance, flat field, sensor and lens correction are off at first. File names get `_linear`, so a source is never overwritten.

### File settings

*   **Format**: JPEG, TIFF, PNG, JPEG XL or WebP, with quality options. **Bit depth**: 8 or 16 bits (TIFF, PNG, JPEG XL). TIFF and PNG compression is always lossless.
*   **Export profile**: the color space of the file, such as sRGB for the web or Adobe RGB, or a printer or paper profile. **Import ICC** adds a profile. **Input ICC** sets the color space of a scan that has none.
*   **Paper ratio**: the shape of the final print, or **Original**.
*   **Resolution**: **Original** (full size), **Print** (size in cm and DPI) or **Pixels** (the long edge in pixels). A Print or Pixels export applies the Lab Sharpening after the resize. **Preview Export Size** shows the frame at this size on the canvas, to judge sharpening and grain.
*   **Destination**: the **Filename Pattern** (see [TEMPLATING.md](TEMPLATING.md)), **Overwrite Existing Files**, and the folder: an `export` subfolder beside each source file (default), the source folder, or a path you pick.

### Export button

Its arrow picks what to export: this frame (`Ctrl+E`), the selected frames or all visible frames. It also opens the [Contact Sheet](#contact-sheet). The text beside it shows how many frames it writes, the file type, the color space and the folder. NegPy asks first when a batch holds unedited frames.

<!-- panel:export_presets -->
### Presets

Saved export recipes: format, size, color, folder and file name. Turn on the ones you want, and **Export Presets** writes each frame once per preset. **Manage** edits them. Presets do not work with Linear output.

<!-- panel:export_alongside -->
### Alongside Exports

Extra files beside the print. Each has a switch on the left and a one-time action on the right.

*   **Printing Notes**: a marked-up copy of the frame with its dodge and burn and print settings, as a darkroom printer keeps. **Preview** shows it (`Shift+N`); **Export Notes** saves it.
*   **Auto Density / Grade**: **Bake on Export** fixes the automatic brightness and contrast of each exported frame, so they do not change later. **Bake to Roll** does it for every visible frame now.
*   **Edit Sidecars**: **Save on Export** writes a `.negpy` file with the edit beside each source. **Export Sidecars** writes them for all visible frames. Right-click a frame → **Load Edit from Sidecar…** reads one back.

<!-- panel:contact_sheet -->
### Contact Sheet

In the menu on the arrow of the **Export** button. A contact sheet shows the whole roll as film strips on one sheet of paper, as a darkroom contact print does.

*   **Contact Sheet…**: opens the sheet. Drag an edge of the paper to resize it.
*   **Film format**: 35mm, 35mm Half Frame or 120 (with **Frame size** for 120).
*   **Paper**, **Width**, **Height** and **DPI**: the sheet's size and resolution. The default paper holds a 36-exposure roll.
*   **Order**: by file name, by date, by roll and frame number, or by scene with a new strip or row for each scene.
*   **Print**: **As Edited**, or **Straight Proof**: the whole roll at one exposure and normal contrast, so you see which negatives are thin or dense.
*   **Pick Frames**: click a frame to leave it out or put it back. Rejects start out.
*   **Edge Print**: the film maker's markings along the edges, such as the film name, frame numbers and the colored lines a stock prints by its perforations.
*   **Roll Label**: the roll name, film, camera and date above the strips. Type your own text in **Label text** to print it instead.
*   **White Paper**: prints on white, which saves ink on a home printer.
*   **Film Edges**: off prints the frames upright, each at its own shape, in rows as on the Light Table. The sheet then has no perforations and no **Edge Print**.
*   **Folder**: the folder for the sheets. Empty uses the export folder.

Sheets are saved as `contact_sheet.jpg` (`contact_sheet_1of2.jpg` and on for a long roll).

<!-- panel:soft_proof -->
### Soft Proof

The **Proof** tab shows on screen how the picture will look when printed on a given printer and paper. It changes the preview only, never the export. Paper cannot show colors as bright as a screen, so a correct proof looks duller.

*   **Proof on Screen** (`Shift+P`): turns the proof on or off. While it is on, the frame info below the photo shows **Proof** and the profile.
*   **Preset**: a saved printer and paper setup.
*   **Profile**: the printer or paper profile. It follows the export profile until you pick one. A gray profile makes the preview gray, so a color frame then shows an amber warning below the photo.
*   **Intent**: **Relative Colorimetric** keeps printable colors exact and clips the rest. **Perceptual** compresses all colors, which suits very colorful pictures. **Saturation** is for charts and graphics.
*   **Black Point Compensation**: maps the darkest tone to the paper's black.
*   **Simulate Paper White** and **Simulate Ink Black**: show the paper's real white and black.
*   **Gamut Warning**: shows colors the printer cannot print as gray.
*   **Proof Scopes**: the histograms, Analysis charts and Zone Overlay show the proofed print. Clipping and the Clipping Overlay count the tones at the paper's own black and white.
*   **Display**: your monitor's profile, found automatically.

---

## 13. Scan tab

Scan film straight into NegPy. The card at the top picks the scanner and holds the **Scan** button. Below it are that scanner's cards and the shared **Output** card.

### Scan New Roll

**Scan New Roll…** (Library tab, or **Load Scans…** on the empty canvas; **New Roll…** on the Output card) sets up a roll before you scan it. The window opens with the choices of your last roll. **Start Roll** empties the Film Strip, saves the choices and opens the Scan tab with the folder, the roll name and the film filled in. The open roll stays in the Library. The first scan creates the new roll.

*   **Roll preset**: fills in the window from a saved set of choices. **Save Preset…** saves the choices you see, without the name, folder, date and place. When you change a choice, the preset shows as **(edited)**: pick its name again to go back to it, or save it again to update it.
*   **Name** and **Folder**: the scans go into a subfolder with the roll's name. **+** steps to the next free name.
*   **Film**: Color, B&W or Slide. Every frame of the roll opens as this film, whichever Scanlight preset takes the picture.
*   **Scanned with**, **Light** and **Half Frame**: the same choices as on the Setup card (§10.1). Light is for a light that NegPy does not control: a Scanlight sets its own, also when you connect it later.
*   **Metadata**: film stock, camera, lens, film format, and more under **More**. The film stock is a label only: it does not change Film. The date and the place are for one roll and do not come back for the next.
*   **Rotate** and **Flip**: turn every frame, so you do not do it frame by frame.
*   **Auto Orient**: turns each photo of this roll upright once (§4.2), whatever **Auto Orient New Photos** in Preferences says. **Rotate** then turns only the photos that Auto Orient is not sure about.
*   **Auto Crop**, **Square First** and **Ratio**: how each new frame is cropped (§4.1).
*   **Edit preset**: the look of each new frame. **Same as Last Edit** carries your last settings, **NegPy Defaults** starts clean, and a saved preset applies its look. The film, the metadata and the crop always come from this window. The light of each scan picks between the print stocks Digital and Pakon. Any other stock in the preset stays.

The window lists what to check on the Scan tab for your scanner. **Start Roll** also clears the frame picks, the crops and the exposure lock of the last film in a film scanner.

To change a roll that you already scan, click the pen on the Output card. Film and metadata change every frame that follows the roll. Rotation, flips, Auto Orient, crop and edit preset change new frames and the frames you have not opened yet. A value you set on the roll itself stays, unless you change it in this window.

<!-- panel:scan_source -->
### Scanner

*   **Scanner**: **Film Scanner** for a dedicated film scanner (the Device, Film & Quality and Framing cards), or **Camera** for a camera on a copy stand (the Camera and Preset cards).
*   **Scan**: starts the scan, and becomes **Stop** while it runs. The text beside or below it shows what the scan will do, then its progress. For a camera, it also names what is still missing.

<!-- panel:scan_device -->
### Device

*   **Backend**: **SANE** (Linux and macOS), **Nikon Coolscan (nkscan)** or **pyOpticfilm (Plustek)**. The controls follow what the scanner reports.
*   **Device**: the scanner; the arrows refresh the list. The eject menu has **Eject Now** and, on a strip or slide feeder, **Eject When Done**, which returns the strip after a batch, or each slide after its scan.
*   **Calibrate** (Coolscan): measures the scanner's light again, as Nikon Scan does. Use it when scans show bands after the scanner is on for a long time. Remove the film first. It takes about two minutes.
*   **Debug log** (Coolscan): writes `nkscan.log` in the NegPy folder. For a bug report, set **Trace**, repeat the problem and attach the file.
*   **Scan Button** (Plustek 8100 V2): starts a scan from the scanner's own button. A held button does not repeat the scan.

NegPy keeps macOS and Windows awake while it scans. On Linux, turn off automatic suspend before a long roll.

**Plustek**: the OpticFilm 8200i SE, 8200i, 8100 V2, 8300i SE, 135i, 7600i v1 and 7600i v2 work; for other models, try SANE. The 135i scans the frames of its holder. After an eject, pull the holder out and insert it again before the next scan. On Windows, set up the USB driver first ([PLUSTEK_WINDOWS.md](PLUSTEK_WINDOWS.md)). **Coolscan**: needs no SANE. On Linux, USB needs a udev rule for vendor `04b0`.

<!-- panel:scan_quality -->
### Film & Quality

*   **Film**: Color negative, B&W negative, Slide or Kodachrome. It sets frame detection, metering, whether infrared is offered and each new frame's Film Mode.
*   **Film format**: the frame length (35mm, 6×6, 6×4.5 and others). It also sets each new frame's crop ratio. Hidden where the holder sets it.
*   **Resolution** and **Bit depth**: the scan's dpi and bits per channel.
*   **Scan mode** (Plustek): **Multi-Pass** averages several scans for less noise; **Adaptive Multi-Exposure** combines a short and a long exposure for more range, with the long exposure set from each frame; **Fixed Multi-Exposure** uses the scanner's one long exposure on every frame, as SilverFast does (8200i SE, 8100 V2 and 8300i SE). The 7600i v2 and 8200i offer Adaptive Multi-Exposure but not Multi-Pass.
*   **Samples** (Coolscan, Dimage Scan Dual IV): reads each line several times, for less noise in the shadows. Slower.
*   **Grain Dissolver** (DiMAGE Scan Elite 5400): moves the scanner's diffuser into the light, for softer grain and an even light. Slower. Previews scan without it.
*   **Quality profile** (Plustek 8100 V2): choose a preset for speed, lower noise, or more detail in dense film. Each preset sets scan mode, passes, samples, and auto-exposure. Change a control to make a custom profile.
*   **Infrared**: **IR** scans an infrared channel, for dust removal on the Retouch card. **ICE** (Coolscan) removes the dust in the scanner instead. A scanner without ICE shows one **IR** toggle. Not for B&W. Both start off for Kodachrome, where ICE can erase fine detail.
*   **Superfine** (Coolscan): scans one line per pass. Slower.
*   **Autofocus**, **Auto-exposure** and **Exposure**: focus and exposure on the scanner, before the scan.
*   **Advanced** (Coolscan): opens the settings below.
*   **Analog Gain** (Coolscan): more or less scanner exposure than the metered one, in stops. The chevron opens **Red**, **Green** and **Blue**, one per channel.
*   **Lock White Balance** (Coolscan): keeps the scanner's own color balance when it meters. Off meters each channel apart, for the most range. It starts on for slides and off for negatives.
*   **Remove Bands** (Coolscan): removes the fine stripes that the sensor rows can leave when they scan together. Hidden where a scan has none, as with **Superfine**.

<!-- panel:scan_framing -->
### Framing

*   **Frames**: `1-6`, `1,2,5`, or empty for all. The strip preview fills it in.
*   **Preview Strip…** (strip feeder): previews every frame, to place the frames and pick them. **Preview…** (manual holder): sets one crop window. **Clear** resets it. **Detect Frames** finds the frames again after the film moves.
*   **Meter Frame…** (Coolscan): measures the exposure on one frame and uses it for every later scan, so all frames of a roll match. **Unlock** ends it. Meter again for each roll.
*   **Prescan…** (Plustek): a quick full preview. Drag a crop, and the next scan reads only that area.

<!-- panel:scan_camera -->
### Camera

Scans with a camera on a copy stand, connected over USB in **PC Remote** mode (macOS and Linux; it needs `python-gphoto2`). With a NegPy **Scanlight**, NegPy also controls the light. CAMERA_SCANNING.md explains the setup.

*   **Camera** / **Light**: the connection status. The light turns amber when it runs warm. On Linux, the Scanlight needs your user in the `dialout` group.
*   **Live View**: a live picture from the camera. Click to place the focus magnifier, and focus until the **Focus meter** reads **at peak**. Set ISO, shutter and aperture here or on the camera. When it closes, the Scanlight goes back to how it was before.
*   **Histogram** and **Zebras**: the frame's histogram, and stripes on parts that are about to clip, in the clipping colors that Color vision sets.
*   **Meter**: sets the shutter so the brightest part that must not clip (a negative's clear film, a slide's highlights) lands just under clipping. Meter before the first scan. Without a calibrated preset, a scan uses the exposure set on the camera, and NegPy asks before it scans unmetered.
*   **Scan** shoots the next frame and imports it; **Retake** (the redo arrow) shoots the last frame again. When a scan clips, the status line tells you how much of the picture clipped. In the Live View window, `Space` or `S` scans and `R` retakes. With a Scanlight, **R**, **G**, **B** and **IR** pick which exposures Retake repeats.
*   **Capture Delay**: waits before the first exposure, so a shaky table can settle.
*   **Keep Light On** (the bulb): keeps the Scanlight lit after each scan, so you can frame the next shot.
*   **Film** (with a Lento Dock): what the dock does when you click Scan. **Next Frame** moves the film one frame after each scan. **Whole Strip** scans every frame, then ejects the strip; Stop ends it. Retake never moves the film. **Eject** moves the strip out. The dock's S button works as Scan.
*   **Shoot Flat Field**: after a whole strip ejects, shoots the empty dock and saves it as the roll's Flat Field profile.

<!-- panel:scan_light -->
### Preset

Shown while a Scanlight is connected. A preset holds the light levels and the camera exposure for one kind of film.

*   **Preset**: the light and exposure for each scan. **+** adds one in three ways:
    *   **Built-in Presets**: ready to use, with no calibration: **White Light**, **White Light + IR**, **Trichrome** and **Trichrome + IR**. They use the camera's exposure, which the meter sets. White Light needs a Scanlight with a white LED (v4, Big Scanlight).
    *   **Calibrate on the Film Base…**: place the rectangle on clear film and run it. NegPy finds the light levels and the shutter.
    *   **Set by Hand**: set the sliders yourself, then save them as a preset. With no camera connected, it saves no exposure, and a scan uses the camera's own.
*   **Red**, **Green**, **Blue**, **White**: the light levels (0 to 255). **Light On** turns the light on to frame the film, or off.
*   **Capture mode**: **Trichrome** takes one exposure per color and joins them; **Single Exposure** takes one exposure with all three colors on. **Blend** holds the camera open in Bulb and turns on red, green and blue in turn, for one file. A Trichrome or Blend preset can switch between the two.
*   **Shutter release** (Blend): what holds the shutter open. **USB** uses the camera's own bulb control. **Cable** uses a release cable in the Scanlight's 3.5mm jack, for exposures up to 2.55 s.
*   **Sensor profile** (Blend preset with no profile of its own): the sensor crosstalk profile for its scans. Scan waits for one. The vials button makes one.
*   **Create Sensor Crosstalk Profile** (Single Exposure or Blend): also saves a sensor crosstalk profile that this preset's scans use (see Calibration, §10.8).
*   **ISO**, **Shutter**, **Aperture**: the preset's exposure. A change holds until you pick the preset again. The gauge button meters.
*   **IR Shutter** and **Infrared** (lights with infrared LEDs): adds an infrared exposure to each scan for IR Removal, saved as an `_IR` file that the Film Strip hides. It needs a full-spectrum or infrared-converted camera and manual focus. Color film only.
*   **Channel Delay**: a pause between the exposures of a scan or a calibration, infrared included, for cameras that need it.

<!-- panel:scan_output -->
### Output

Shared by both scanners.

*   **Folder**: where scans are saved.
*   **Scans are**: **Separate Photos** go into the folder and inherit no roll settings, as for a box of mixed slides. **One Roll** opens the scans as a roll, and its frames can share settings.
*   **Roll** (One Roll): the roll's name and its subfolder. Leave it empty to make the folder itself the roll. **+** steps to the next unused name (`Roll001` to `Roll002`).
*   The line below shows where the next scan goes. It warns when Separate Photos would land in a folder that is already a roll.
*   **New Roll…**: sets up the next roll in one window. A line below shows what the next roll, or the roll you scan now, starts with. The pen changes it. **×** drops it before the first scan.
*   **Format** and **Filename** (film scanner): TIFF, or TIFF (mono) for B&W, and the file name pattern (`{{ date }}`, `{{ seq }}`).

<!-- panel:scan_strip -->
### Strip preview

Shows the whole strip, to place and pick the frames before the scan. Click a frame to open it large on the right.

*   **All**, **None** and the number under each frame pick the frames to scan. A frame that is off is dark.
*   **Crop**: drag on the large picture. **Clear Crop** removes the crop of this frame, and **Clear Crops** removes all of them.
*   **Offset** (Frame): moves this frame alone. Click the value to type one. The white box shows the frame NegPy found.
*   **Preview This Frame** (eye, strip feeder): scans this frame's preview again.
*   **Offset** (Whole Strip): moves every frame along the film to line it up with the pictures. An amber line says when it cuts into a picture.
*   **Drift**: an offset that grows from frame to frame.
*   **Preview All** (strip feeder) or **Detect Frames** scans the previews. **Stop Preview** or `Esc` ends this early and keeps the frames found.
*   **Size** sets the tile size.
*   **Keys**: in the strip, the arrow keys change the frame and `Space` turns it on or off. In the large picture, the arrow keys move the crop, `Shift` with them resizes it, and `Delete` removes it.
*   **Apply Framing** keeps the framing, and **Scan** also starts the scan. **Cancel** asks before it drops your changes.

---

## 14. Preferences

**⋯** menu → **Preferences…** (`Ctrl+,`). Changes apply at once; a row says when it needs a restart.

### Interface

*   **Language**: English, Simplified Chinese, Japanese, Korean, German, Vietnamese, Norwegian Bokmål or Italian, after a restart.
*   **Control names**: **Darkroom**, as in this guide, or **Digital**, as in other photo editors, after a restart. NegPy also asks on its first start. Digital shows Print Density as Exposure and ISO-R Grade as Contrast, for example. It turns the density and vignette sliders and their shortcuts round, so higher is lighter, and Contrast runs from -100 to 100. Edits, presets and pictures stay the same, and the **ⓘ** guides follow the names.
*   **UI scale**: 80% to 200%, after a restart.
*   **Color scheme**: **Dark** or **Gray** panels, after a restart.
*   **Color vision**: colors for marks that differ by color alone (dust overlay, masks, Zone Overlay, clipping). Pick the setting for protanopia or deuteranopia, tritanopia, or achromatopsia.
*   **Shortcut Hints** (on at first): after you use a control with the mouse, a toast on the canvas shows its keyboard shortcut, once per session.
*   **Analysis Below Controls**: puts the Analysis card at the bottom of the panel, so the controls start right under the tabs. Off is the default.
*   **Customize Shortcuts…**, **Edit Toolbar…** and **Reset Panel Layout**.

### Canvas & Film Strip

*   **Canvas background**: from black to white. Mid gray is best for judging a print. The strips above and below the photo take the same color.
*   **Photo Outline**: draws a thin line around the photo on the canvas. Off is the default.
*   **Film Strip Scroll Bar**: shows the scroll bar under the Film Strip. On is the default. Off, scroll the strip with the wheel or a trackpad. Right-click the strip for the same toggle.
*   **Sticky Zoom**: keeps the zoom when you change frames. **Reverse Scroll Zoom**: scroll up zooms out.

### Frames & Edits

*   **Carry Settings Between Frames** and **Persistent Settings…**: what a new frame takes from the last one (§1).
*   **Update Thumbnails Automatically**: renders thumbnails in the background with each frame's settings, Auto Crop included. A new frame gets this once, after the quick previews of the roll. An out-of-date thumbnail is rendered again when a roll opens and after a change to many frames. Off (the default), a new frame keeps its quick preview, and an out-of-date one its amber dot, until you open it or use **Update Thumbnails**.
*   **Measure Roll Average Automatically**: measures the roll average in the background when a frame is new or its crop or Metering changes. On is the default. Off, the average changes only when you run **Roll Analysis**.
*   **Manage Database…**: sizes, clearing saved edits, and library folders.

### Performance

*   **GPU Acceleration**: renders on the graphics card. Off uses the slower CPU. Exports look the same, but the canvas shows only the small preview, without the full detail of the scan. If the GPU fails at launch, an amber line here says so.
*   **GPU texture cap**: the largest image the GPU loads at once. At 0, an integrated GPU uses 6144 px and other GPUs have no limit. A value here replaces that limit. Lower it if exports run out of GPU memory.
*   **Reduce Export Memory Use**: exports in smaller pieces, for a computer where exports run out of GPU memory.
*   **Preview size**: the size of the small preview, which an edit shows first. Higher is slower and uses more memory.
*   **Preview cache**, **Preview cache limit**, **Full-size buffers** and **Rendered frames**: how much memory NegPy uses. **Full-size buffers** holds half-frame pairs only. Each row shows the recommendation for this computer. You can set a higher value, and the hint then turns amber.

### ML Models

*   **Search by Meaning**: find frames by description (§2).
*   **Auto Orient New Photos**: turns each photo upright once, when you first load it (§4.2). On is the default. A roll that **Scan New Roll…** starts has its own choice.
*   **Auto Orient Model**: **Full** (43 MB) is sure about a few more photos. **Lite** (10 MB) is faster on most computers.

### Startup override (`override.toml`)

If NegPy crashes at launch or draws wrongly, edit `Documents/NegPy/override.toml` (made on first run) and restart. Its values win over Preferences.

| Setting | Values | Effect |
|---------|--------|--------|
| `rendering.backend` | `"auto"`, `"vulkan"`, `"dx12"`, `"metal"`, `"cpu"` | How images are processed. `"cpu"` turns the GPU off. |
| `display.qt_rhi_backend` | `"auto"`, `"vulkan"`, `"d3d12"`, `"metal"`, `"opengl"`, `"software"` | How the window is drawn. |
| `display.qt_platform` | `"auto"`, `"xcb"`, `"wayland"` | Window system (Linux only). |
| `logging.level` | `"debug"`, `"info"`, `"warning"`, `"error"` | How much NegPy logs. Use `"debug"` for a bug report. |

The memory rows of Preferences can be set here too (`max_texture_size`, `preview_render_size`, `preview_cache_max_bytes`, `preview_cache_max_entries`, `preview_cache_max_full_res_entries`, `render_memo_max_entries`).

**Common fixes:**

*   **Crashes at once on Linux**: `backend = "cpu"` or `qt_rhi_backend = "opengl"`.
*   **Black or empty preview on Windows**: `backend = "dx12"` or `qt_rhi_backend = "software"`.
*   **Wayland drawing problems**: `qt_platform = "xcb"`.
*   **GPU out of memory during export**: `max_texture_size = 4096`.

---

## 15. Updating NegPy

NegPy checks for a new version at startup. A new release puts a green dot on **⋯** and adds **Update to vX.Y.Z…** to its **Help** menu. **Check for Updates…** checks by hand.

**Install Update** downloads the new version, closes NegPy, installs it and opens it again. On Windows, approve the administrator prompt *before* NegPy closes. If the update fails, your install stays as it was. Your edits, presets and settings are not touched.

When NegPy cannot update itself, for example when it runs from source, the button reads **Open Releases Page**.

---

## Additional Info

*   Nikon Z 8 and Z 9 NEFs in **HE** or **HE\*** compression cannot be opened. Shoot **Lossless Compressed**, or convert them with Adobe DNG Converter.
*   **Edits** are saved in a local database by file content, so files can move or be renamed. **Edit Sidecars** (Export tab) can also write them as `.negpy` files.
*   NegPy saves an edit when you change frames or export. Closing NegPy before that can lose the last changes.
*   [KEYBOARD.md](KEYBOARD.md) lists every shortcut, [TEMPLATING.md](TEMPLATING.md) explains file name patterns, and [PIPELINE.md](PIPELINE.md) explains the processing in depth.
