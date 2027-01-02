# NegPy User Guide: panels in the Digital control names

A panel not listed here reads the same in both sets and comes from docs/USER_GUIDE.md. Each marker holds the hash of its Darkroom panel.

<!-- panel:analysis src:5a2295d5 -->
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

Click a zone on the strip, then a spot on the picture, and that spot prints in that zone. One pin sets Exposure; a second also sets Contrast. **Place Zones** (or Enter) applies it; `Esc` cancels.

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

<!-- panel:basic src:24d3a440 -->
## Basic: the controls most frames need

The first tab under **Frame**. Each control here is the same one as on its own card, so a change shows in both places.

*   **Auto**: lets NegPy set the brightness and contrast of each frame (Auto Exposure and Auto Contrast together).
*   **Pick WB**: click something in the picture that should be gray, and NegPy corrects the color.
*   **Test Strip**: puts lighter, darker, lower-contrast and higher-contrast versions around your photo. Click the one you like.
*   **Auto Crop**: finds the edges of the picture and crops to them.
*   **Exposure**: how light or dark the print is. Higher is lighter.
*   **Contrast**: higher gives more contrast.
*   **Temperature**: makes the picture warmer or cooler.
*   **Print Saturation**: color strength in the print. 1 is unchanged.
*   **Sharpening**: makes detail crisper.
*   **Print stock**: the paper the picture prints on.

When this tab opens, the Color, Tone and Paper Response cards go back to **Global**, so these controls change the whole picture.

<!-- panel:autocrop src:ddc1a630 -->
## 4.1 Crop

Choose the part of the picture to keep, by hand or with Auto Crop.

*   **Draw**: drag a crop on the picture. Drag a corner to resize it, the inside to move it, or outside the box to rotate. `Enter` or **Done** keeps the crop, and `Esc` puts back the crop you had before. On a turned or tilted picture, the crop stops at the edge of the scan. The **×** removes a crop you drew. Drawing turns Auto Crop off.
*   **Auto Crop** (also on the Geometry tab's bar): finds the edges of the picture and crops to them. It looks once: when you turn or tilt the picture, the crop goes with it. To look again, turn Auto Crop off and on.
*   **Ratio**: the crop shape, like `3:2` or `1:1`, turned to fit the frame. **Free** uses the shape NegPy finds, and you can drag one side at a time. **Detect** picks the nearest standard shape.
*   **Guide**: composition lines, like thirds, while you draw. The rotate button turns them.
*   **Mode** (Auto Crop Settings fold): **Image only** crops to the picture. **Film edge** keeps the whole film with its border and holes.
*   **Crop Offset** and **Border Trim** (fold under Mode; Darkroom: Rebate Trim): move the crop inside (positive) or outside (negative) the found edge, and set how far it cuts into the film border (Image only). 0% stops at the film edge and 100% at the picture edge; above 100% cuts into the picture to remove a white border.
*   **Square First**: straightens the frame to its film edges before Auto Crop crops it.
*   **Orient After Crop**: turns the picture upright after Auto Crop crops it. A frame you rotated stays as it is.
*   **Crop All Frames** (Image only): crops every frame together. Clear frames help unclear ones, and crops you drew stay.

Auto Crop needs the scanner light or holder to be the brightest part of the scan. It leaves a frame alone when the picture is as bright as the light, or when the next frame fills a large part of one side. Crop such a frame by hand, or use **Film edge** and trim in.

<!-- panel:tone src:fe45925b -->
## 5.1 Tone: brightness and contrast

How light or dark the print is, and how much contrast it has.

*   **Exposure** (Darkroom: Print Density): how light or dark the print is. Higher is lighter.
*   **Contrast** (Darkroom: ISO-R Grade): higher gives more contrast; about 0 is normal.
*   **Auto** (the wand, also on the Exposure tab's bar): **Auto Exposure** and **Auto Contrast** set brightness and contrast for each frame, so a roll prints evenly. A slider then shows the automatic value: move it to adjust, double-click it to go back. Right-click the wand to turn both on or off. The Auto menu also has:
    *   **Set Targets…**: the brightness and contrast Auto aims for.
    *   **Bake Auto Exposure/Contrast**: keeps this frame's automatic values and turns Auto off for it.
    *   **Hold Black**: when you lighten the shadows, the deepest blacks stay black.
*   **Test Strip** (`Shift+T`): versions around your photo, darker toward the bottom and with more contrast toward the right. Click one to move there, then press **Keep**.
*   **Shadows** / **Highlights** (fold under Exposure; Darkroom: Shadows and Highlights Density): lighten or darken only the shadows or the highlights. Higher is lighter.
*   **Shadow Contrast** / **Highlight Contrast** (fold under Contrast; Darkroom: Shadows and Highlights Grade): contrast in the shadows or the highlights only.
*   **White Point** / **Black Point**: how early the bright parts reach white and the dark parts reach black. Higher makes that end lighter; lower makes it darker.
*   **Effects** (fold; Darkroom: Printing Aids):
    *   **Highlight Detail** (Darkroom: Preflash): brings back detail in the brightest areas. The whole picture gets a little darker, so raise Exposure after it.
    *   **Diffusion**: a soft glow; dark areas spread into bright ones.
    *   **Local Tone Mapping** (Darkroom: Contrast Mask): opens up large dark areas and holds back large bright ones, and keeps fine detail. Fujifilm Frontier scanners get a similar effect with HyperTone. Areas far from mid-gray change most, so a low-contrast frame changes little.
*   **Global / R / G / B**: R, G or B applies the contrasts and the points to one color only, for a cast that differs between shadows and highlights.

<!-- panel:color src:f8b78bcc -->
## 5.2 Color: white balance and color casts

This card (Darkroom: Filtration) corrects the color of the print, as the color filters of a darkroom enlarger do. **Global / Shadows / Highlights** applies the color controls to the whole picture, or mostly to its dark or bright parts.

*   **ML AWB** (color negative): auto white balance. A downloaded model reads the color of the light and corrects it, for example under a hazy sky. **Strength** sets how far. The other controls work on top of it. To switch it on several photos, right-click them in the Film Strip. Turning it on sets **Temperature** and the other colors to neutral, as the **ML AWB Frame** and **ML AWB Roll** commands do. Those run it again each time.
*   **Pick WB**: click something in the picture that should be gray, and NegPy corrects the color to make it gray.
*   **Temperature**: makes the picture warmer or cooler.
*   **Red/Cyan**, **Green/Magenta**, **Blue/Yellow** (Darkroom: Cyan, Magenta, Yellow): shift the color toward the one or the other.
*   **Ring-around** (`Shift+F`): puts six slightly different colors around your photo. Click the one that looks right, then press **Keep**. It can change the whole photo, or mostly its shadows or highlights.
*   **Cast Removal**: removes a color cast that differs between the dark and bright parts of the picture. It starts at 0.5 (half) on color negatives and at 0 on slides. Leaves, sky and water do not count as gray, so they keep their color.
*   **Filter**: a colored filter, as on the camera lens for black-and-white film. It shows only on a color negative or color slide in B&W, and replaces the controls above. Each filter darkens the colors opposite to its own. Yellow #8, Deep Yellow #15, Orange #21 and Red #25 make a blue sky darker, step by step. Red also makes leaves dark and skin pale. Yellow-Green #11 and Green #58 make leaves lighter and skin darker. None gives the look of a normal black-and-white film.

<!-- panel:paper src:2c033dcc -->
## 5.3 Paper Response: the paper

The paper the picture prints on, and how it turns light into tones from black to white.

*   **Print stock**: the paper. A real paper sets the contrast curve and the colors from its maker's data. **Digital (Adobe RGB)**, the default, is an ideal paper. **Digital (Pakon)** has the colors of a Pakon lab scanner. **Digital (Frontier)** has the colors and the contrast curve of a Fujifilm Frontier lab scan. **Digital (Nikon Scan)** has those of Nikon Scan, the software of the Nikon Coolscan film scanners.
*   **Paper Test Strip** (the striped button): prints your photo on every paper, in the groups of the Print stock list. Click a paper to use it, then press **Keep**. A double-click does both.
*   **Print Saturation** (Darkroom: Dye Separation): color strength in the print. 1 is unchanged. **Color Protection** (Darkroom: Separation Damping) puts more of the change on dull colors and less on strong ones. **Saturation** on the Look tab changes all colors evenly instead.
*   **Paper White**: shows the white of real paper, a little darker than pure white.
*   **Paper Black**: shows the black of real paper, a little lighter than pure black.
*   **Curve Shape** (fold):
    *   **Midtone Contrast** (Darkroom: Snap): contrast in the middle tones. Black and white do not move.
    *   **Soft Lows** (Darkroom: Toe): shapes how the shadows reach black. Positive makes the change softer and opens the shadows, negative makes it harder. Black does not move.
    *   **Soft Highs** (Darkroom: Shoulder): shapes how the highlights reach white. Positive makes the change softer, negative makes it harder and can lose detail. White does not move.
*   **Global / R / G / B**: R, G or B applies the curve controls to one color layer.

<!-- panel:local src:bc90ca3f -->
## 5.4 Dodge & Burn: lighten or darken areas

Draw a shape, then make only that area lighter (dodge) or darker (burn). A slide does not use this card, but its masks stay.

*   **Draw**: click to place points. Double-click, press Enter or click near the start to close the shape. Drag a point to move it, click a "+" on an edge to add one, and right-click a point to delete it.
*   **Oval**: drag out an oval. Its handles move, stretch and turn it.
*   **Card**: a burn that fades out, like a card moved over the paper. Drag from the full-strength edge (solid line) to where it ends (dashed line).
*   **Mask list**: click a mask to select it. Its icons turn it on or off, invert it (act everywhere except inside it), show its outline or delete it. The controls for the selected mask show under the list.
*   **Burn**: positive darkens the area, negative lightens it. The unit is stops: +1 doubles the light.
*   **Feather**: how soft the edge is.
*   **Contrast** (Darkroom: Grade): contrast inside the mask. Positive gives more contrast.
*   **Highlight Detail** (Darkroom: Flash): brings back detail in bright areas inside the mask.
*   **Color** (Darkroom: Filtration; fold): **Red/Cyan**, **Green/Magenta** and **Blue/Yellow** change the color inside the mask only, on top of the Color card. Raise Blue/Yellow to warm a blue shadow. Black and white does not use it.
*   **Tone Limit**: **Highlights** or **Shadows** makes the mask act only on tones lighter or darker than **Tone Zone** (0 is black, V middle gray, X white). A sky burn then stops at the skyline. **Tone Softness** sets how gradually it starts.

**Printing Notes** (`Shift+N`) marks the masks on the picture with their numbers and values, as a printer's notes do.

<!-- panel:lab src:83649d68 -->
## 6.1 Lab: color and detail

The adjustments a lab scanner makes after the print.

*   **Saturation** (Darkroom: Chroma): color strength. 1 is unchanged, 0 is black and white.
*   **Skin Protection**: keeps skin tones from getting too strong in color.
*   **Chroma Denoise**: removes colored speckles. Film grain stays. It is on at 2.5 for color film.
*   **Sharpening**: sharpens detail without colored edges. Its fold holds **Method** (Unsharp Mask makes edges crisper; Deconvolution undoes the scanner's blur), **Radius** (the size of the detail, in exported pixels; judge it in **Export Size** or with the **Grain Focuser**) and **Masking** (sharpen only edges, so sky and skin stay smooth).
*   **Auto Masking** (the wand beside Method, also on the tab header): sets Masking from the grain of each frame. Masking shows the value in use, and a drag moves it up or down from there. An export measures the grain again at its own size.
*   **Clarity** (Darkroom: CLAHE): local contrast, to bring out detail. Strong values can look unnatural.
*   **Grain Reduction**: smooths the film grain and keeps edges. It measures the grain of each scan, so one value fits any film or scanner. Zoom to 100% to see it. With GPU Acceleration off, use **Export Size** or the **Grain Focuser**. It is off at 0.
*   **Glow** (Effects fold): a soft glow around bright areas, like the soft focus of a minilab scanner.
*   **Halation** (Effects fold): a red glow around bright areas, as some films give.

<!-- panel:finish src:0e98fdde -->
## 7.2 Finishing: vignette, carrier, border

How the print is presented. The other sliders of each effect show once its first slider is not 0.

*   **Vignette**: **Amount** (Darkroom: Burn) lightens (positive) or darkens (negative) the edges. **Size** sets how far it reaches. **Roundness** goes from round (0) to the shape of the print (1).
*   **Filed Carrier**: **Width** draws a rough black frame around the picture, as a darkroom negative carrier that was filed wider does. **Roughness**, **Flare** (a gray glow outside the frame) and **Corners** shape it.
*   **Border**: **Width** puts a mat around the print. **Bottom Weight** makes the bottom wider, as on a framing mat. **Color**: **Paper White** matches the paper, **Custom** uses a color you pick.

<!-- panel:film src:a811de4d -->
## 10.1 Setup

What the film is and how you scanned it. These choices decide which cards and controls show.

*   **Color / B&W / Slide**: color negative (C-41), a black-and-white print, or slide (E-6 and similar). B&W prints any negative in black and white. On a color negative, the Color card then gives a contrast Filter.
*   **Positive** (Slide only): for a file that is already a positive, such as a scanned print or another app's export. NegPy then skips inversion and metering. A Slide of a scanned or finished file (TIFF, JPEG, JXL, scanner DNG, Pakon, Noritsu, Coolscan, Flextight), or an HDR merge or stitch of them, starts Positive. For a faded scan, use the Fade Restoration card.
*   **B&W Slide** (Slide only): renders the slide in black and white, for B&W reversal film such as Scala. A color slide then gets the Filter.
*   **Encoding** (Positive TIFF): how the samples encode light. **Auto** reads the file's ICC profile, else takes linear above 8 bits and sRGB at 8 bits. **Linear** is a scanner's linear output, such as Nikon Scan with color management off. **2.2** is a 2.2 gamma in Adobe RGB primaries.
*   **Scanned With** (fold): how you scanned this frame.
*   **Camera / Film Scanner**: what you scanned this frame with, read from the file until you pick one. A pick also sets the Scan tab's scanner. With no frame open, it sets the next scan.
*   **White Light / Narrowband Light** (not for a B&W negative): the light behind the negative, such as a lightbox (white) or a Scanlight (narrowband). A pick also applies to new files.
*   **White Balance** (camera): **Camera WB** uses the camera's white balance. **Linear RAW** decodes neutral, for narrowband light. Camera and Light set it.
*   **Use on Whole Roll**: gives the whole roll this frame's choices.
*   **Auto Orient Roll**: turns every frame upright (§4.2).
*   **ML AWB Roll**: balances every color negative (§5.2).

Each frame keeps its own choices, so a roll can mix camera and film scanner frames. A pick changes the selected frames and keeps a print stock you picked.

A camera shows Raw Decode and Optics. Narrowband light also shows Trichrome and Calibration.

<!-- panel:process src:dbdec75e -->
## 10.4 Metering: negative → positive

To turn a negative into a positive, NegPy measures its darkest and brightest parts (the black and white points) and the color of the film. These controls set what it measures.

*   **Measure Alone**: takes this frame, or each selected frame, off the roll or scene average and measures it on its own, from its current crop.
*   **Draw Region**: draw an area, and NegPy measures only that area. Double-click inside or press `Enter` to confirm, and `Esc` puts back the region you had before. **×** clears it.
*   **Analysis Buffer**: ignores a border around the frame when measuring, so film edges and holders do not count.
*   **Clipping**: how much of the print is pure black or pure white.
*   **Lock Bounds**: keeps this frame's black and white points, even when the crop or Roll Analysis changes.
*   **Luma Range Clip** (fold): how tightly black and white are set. Positive gives more contrast, for dense or foggy negatives. Negative keeps more shadow and highlight detail.
*   **Color Clip** (fold): how tightly the color balance is set.
*   **Dmin** / **Dmax** (Pick by Hand fold): for a frame that NegPy measures badly. Click **Dmin**, then the film base or the deepest shadow, to set the black point. Click **Dmax**, then the brightest highlight, to set the white point. Each **×** clears its own point. Both are off while the frame prints on the roll average.

A **slide** needs no inversion: the tone controls shape the picture directly. Auto Exposure and Auto Contrast start off; turn them on for a faded slide. On a slide, Draw Region sets the area that Estimate, Remove Stain, Cast Removal, Auto Exposure and Auto Contrast measure. Draw it before you click Estimate.

<!-- panel:export_alongside src:ef285087 -->
## Alongside Exports

Extra files beside the print. Each has a switch on the left and a one-time action on the right.

*   **Printing Notes**: a marked-up copy of the frame with its dodge and burn and print settings, as a darkroom printer keeps. **Preview** shows it (`Shift+N`); **Export Notes** saves it.
*   **Auto Exposure / Contrast**: **Bake on Export** fixes the automatic brightness and contrast of each exported frame, so they do not change later. **Bake to Roll** does it for every visible frame now.
*   **Edit Sidecars**: **Save on Export** writes a `.negpy` file with the edit beside each source. **Export Sidecars** writes them for all visible frames. Right-click a frame → **Load Edit from Sidecar…** reads one back.
