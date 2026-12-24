# Minolta DiMAGE Scan Elite 5400 and 5400 II

NegPy drives the DiMAGE Scan Elite 5400 (USB id `0686:400e`) and the Konica Minolta DiMAGE Scan
Elite 5400 II (USB id `132b:0012`) through the `dimage5400` driver. The driver talks to the scanner
directly over USB. It needs no vendor software and no firmware file. The two models share one
backend: select **Minolta DiMAGE Scan Elite 5400 / 5400 II** in the Scan panel, and the panel
lists whichever model is connected.

## Install

```bash
uv sync --group dimage5400
```

On Linux, give your user access to the scanner with a udev rule, then reconnect the scanner:

```bash
sudo tee /etc/udev/rules.d/60-dimage5400.rules <<'EOF'
SUBSYSTEM=="usb", ATTR{idVendor}=="132b", ATTR{idProduct}=="0012", MODE="0666", TAG+="uaccess"
SUBSYSTEM=="usb", ATTR{idVendor}=="0686", ATTR{idProduct}=="400e", MODE="0666", TAG+="uaccess"
EOF
sudo udevadm control --reload-rules && sudo udevadm trigger
```

On Windows, assign the WinUSB driver to the scanner once, with [Zadig](https://zadig.akeo.ie):

1. Connect the scanner and switch it on.
2. In Zadig, select **Options > List All Devices**, then select the scanner (USB ID `0686 400E`
   for the 5400, `132B 0012` for the 5400 II).
3. Set the target driver to **WinUSB** and select **Replace Driver** (or **Install Driver**).

The Windows build includes libusb. While WinUSB is assigned, the Minolta software does not see
the scanner. To go back, uninstall the device in Device Manager with **Delete the driver
software** selected, then reconnect it.

## Start-up order

The scanner does not accept a film holder until the host has calibrated it. The driver runs this
calibration when it opens the scanner with the slot empty.

1. Switch the scanner on with no holder inside. Wait until the lamp stops blinking.
2. Open the Scan panel (or refresh the device list). This calibrates the scanner.
3. Start a preview or a scan, then insert the holder when the panel asks for it. The scanner
   pulls it in.

The 5400 pulls a holder in only while the host asks for the holder state, so insert it while a
preview or scan waits for it. The 5400 II takes it at any time after the calibration.

The calibration stays valid while the scanner is on. If the scanner rejects the holder, eject it,
refresh the device list, and insert it again.

A fast-blinking lamp is an error state. Switch the scanner off, remove the holder, and switch it on
again.

## Grain Dissolver

The 5400 has a diffuser that it can move into the light path. The **Grain Dissolver** toggle in
the Scan panel turns it on for scans; previews scan without it. It softens grain and evens out
the light, and scans take longer. The driver keeps a separate calibration and film-path profile
for each position, and uses the ones that match the scan.

## Measure the film-path profile

The light source gives an uneven pattern that shows only when film is in the light path. The driver
removes it with a profile of your scanner. Do this once per scanner, and on the 5400 once more with
`--grain-dissolver`.

1. Put a strip with a clear frame (an unexposed frame or the leader) in the holder. Leave one slot
   without film.
2. Run the command. It finds the clear frame and the open slot, and asks before it goes on.

   ```bash
   uv run dimage5400 profile
   ```

3. Eject the holder. Turn the strip half a turn flat on the table, so that the other end goes in
   first. Keep the same side down.
4. Insert the holder and run the same command again.

`uv run dimage5400 profile --help` lists the options.

## Frame position

The holder positions six frames at fixed places. A strip that sits short of the frame marks moves
every frame along the feed. Use the frame offset in the strip preview to move the scan window.
