# NegPy-Benutzerhandbuch

NegPy ist eine virtuelle Dunkelkammer, die Filmscans zu fertigen Bildern macht. Deine Originaldateien bleiben unverändert. NegPy speichert deine Bearbeitungen in einer lokalen Datenbank. Wähle die Sprache unter Einstellungen → Oberfläche → Sprache und starte NegPy neu. Die Option „Systemstandard“ folgt der Systemsprache und nutzt Englisch, wenn NegPy diese Sprache nicht kennt. Fehlt eine Übersetzung für einen Bereich, zeigt NegPy den englischen Text.

<!-- panel:library src:8af7450c -->
### Bibliothek

Der Tab **Bibliothek** (`Ctrl+L`) listet deine **Rollen**. Eine Rolle ist eine benannte Gruppe von Bildern, meist ein Film: eine **Ordnerrolle** oder eine **virtuelle Rolle**. NegPy verschiebt, benennt oder löscht deine Dateien nie.

*   **+**: **Ordner als Rolle importieren…** macht aus einem Ordner eine Rolle und öffnet sie. **Unterordner als Rollen importieren…** macht aus jedem Unterordner mit Bildern eine Rolle. Auf die Bibliothek gezogene Ordner werden ebenfalls importiert.
*   **Neue Rolle scannen…**: richtet die nächste zu scannende Rolle ein.
*   **Klicke** auf eine Rolle, um über der Liste einige ihrer Fotos und ihre Angaben zu sehen. **Doppelklicke** darauf (oder drücke Enter), um sie zu öffnen.
*   **⋮** oder Rechtsklick zeigt, was du mit einer Rolle gerade tun kannst: **Öffnen**, **Alle entladen…**, **Rollenanalyse**, **Umbenennen…**, **Ordner suchen…**, **Fehlende Bilder entfernen…**, **In Ordnerrolle speichern**, **Entfernte Bilder wiederherstellen…**, **Rolle zurücksetzen…** und **Löschen…**. Löschen behält die Dateien und ihre gemeinsamen Bearbeitungen und vergisst den Rest. Aktualisieren fügt eine gelöschte Ordnerrolle nicht wieder hinzu.
*   **Rollen filtern…** (`Ctrl+F`) findet Rollen nach Name, Ordner oder Film. **Sortieren** ordnet sie nach Name oder nach dem Datum, an dem du sie hinzugefügt hast. **⋮ → Aktualisieren** findet neue Unterordner und zählt die Bilder neu. **⋮ → Suchfilter…** listet Ordnernamen, die übersprungen werden (zuerst `export`). Ein Filter blendet eine Rolle aus, die er überspringt, und ihre Einstellungen bleiben erhalten.

Eine Rolle, deren Ordner oder Bilder außerhalb von NegPy verschoben wurden, zeigt **Ordner fehlt** oder **Dateien fehlen**. **Ordner suchen…** findet den neuen Ordner. Passt ein Ordnername zu deiner Ausrüstung ("penf" für "Pen F"), öffnen sich die Rolleneinstellungen schon ausgefüllt.

Eine Ordnerrolle enthält nur die Dateien ihres Ordners. Eine Datei, die du aus einem anderen Ordner hinzufügst, bleibt nur für diese Sitzung.

Um die Bilder im Filmstreifen als Rolle zu speichern, nutze den Filmstreifen. **In Ordnerrolle speichern** macht aus Bildern, die alle aus einem Ordner stammen, die Rolle dieses Ordners. Seine anderen Dateien erscheinen als entfernt. **Als virtuelle Rolle speichern…** behält genau diese Bilder, aus beliebigen Ordnern. In Ordnerrolle speichern macht auch aus einer virtuellen Rolle eines Ordners die Rolle dieses Ordners. Die neue Rolle startet mit den Einstellungen, den Kartensperren und den nur in dieser Rolle gemachten Bearbeitungen der geöffneten Rolle. Ein Bild hat in jeder Rolle, die es enthält, dieselbe Bearbeitung. Rechtsklick → **In dieser Rolle unabhängig bearbeiten** gibt ihm in einer Rolle eine eigene Bearbeitung.

<!-- panel:frames src:29f0af49 -->
### Filmstreifen

Der **Filmstreifen** zeigt die geöffneten Bilder in einer Reihe. Ziehe seinen oberen Rand nach oben, um die Bilder zu vergrößern. Ein Doppelklick öffnet den Tab **Bild**.

Die Zeile **Rolle** der Werkzeugleiste enthält:

*   Den Namen der Rolle und die Anzahl der Bilder, der behaltenen und der verworfenen Bilder.
*   Das **Filterfeld**: Gib einen Teil eines Dateinamens ein oder Begriffe wie `film:portra iso:>=400` (siehe unten). Die Suchschaltfläche oder **Enter** durchsucht die ganze Bibliothek.
*   **Sortieren**: nach Name, Datum, Szene oder nach Rolle und Bildnummer.
*   **Bogenfilter**: alle Bilder, nur behaltene, verworfene ausblenden, nur unmarkierte oder die Bilder, bei denen Auto-Aufrichten unsicher war. Die Schaltfläche ist hervorgehoben, solange ein Filter Bilder ausblendet.
*   **Rolleneinstellungen** (das Etikett): Ausrüstung und Filmdetails für dieses Bild, die Auswahl oder die Rolle.
*   **Anwenden**: kopiert gewählte Einstellungen dieses Bildes auf die Auswahl oder die Rolle.
*   **Bilder**: **Dateien hinzufügen…**, **Ordner hinzufügen…**, **Rollennotizen importieren…**, **In Ordnerrolle speichern**, **Als virtuelle Rolle speichern…**, **Vorschaubilder aktualisieren**, **Hot Folder** (lädt neue Dateien, die ein Scanner im Ordner des neuesten Bildes speichert), **Entladen…**, **Alle entladen…** (leert den Filmstreifen; die Rolle bleibt in der Bibliothek), **Bilder auf Standard zurücksetzen…**, **Entfernte Bilder wiederherstellen…** und **Hilfe zum Filmstreifen…**.

Die Raster-Schaltfläche öffnet den **Leuchttisch** (`Shift+G`): die ganze Rolle in Zeilen, zum Sortieren. Ein Klick wählt ein Bild, ein Doppelklick oder `Enter` öffnet es im Tab **Bild**. Die Werkzeugleiste wirkt auf die gewählten Bilder: **Behalten**, **Verwerfen**, Drehen und Spiegeln, **Auto-Zuschnitt** und **Export**. Das Menü **Auswahl** enthält das ganze Rechtsklick-Menü. Der Regler **Bilder pro Zeile**, `+` und `-` oder `Ctrl` mit dem Mausrad ändern die Bildgröße. `Esc` geht zurück, ebenso ein Werkzeug oder eine Vorschau auf der Arbeitsfläche.

#### Filtern

Ein einfaches Wort passt auf den Dateinamen. Begriffe der Form `field:value` passen auf Bilddaten, und ein vorangestelltes `-` schließt aus:

| Begriff | Findet |
|---|---|
| `film:portra` | Filmsorte, die "portra" enthält |
| `camera:"Nikon F3"` | Anführungszeichen für einen Wert mit Leerzeichen |
| `iso:>=400` | Zahlen nehmen auch `>`, `>=`, `<`, `<=` |
| `date:2024-03` · `shot:>=1998` | Dateidatum · Aufnahmedatum |
| `place:tokyo` · `lens:` · `roll:` | andere Metadatenfelder |
| `scene:beach` | Bilder in einer Szene |
| `keeper:` · `rejected:` · `edited:` | markierte oder bearbeitete Bilder |

Begriffe lassen sich kombinieren: `film:portra iso:>=400 -rejected:`. Metadaten-Begriffe passen nur auf Bilder, deren Metadaten du ausgefüllt hast. **Suche nach Bedeutung** (aktiviere sie unter Einstellungen → ML-Modelle) findet Bilder über eine Beschreibung, zum Beispiel "ein Hund am Strand".

<!-- panel:analysis src:5a2295d5 -->
## 3. Analyse-Anzeige

Diese Anzeige beschreibt das aktuelle Bild, während du bearbeitest.

#### Diagramm

*   **Kurve**: die Kurve des Papiers, vom Negativ (quer) zum Abzug (nach oben). Steiler bedeutet mehr Kontrast. **Negativ** und **Abzug** zeigen je ein Histogramm; **Beides** zeigt beide. Fahre mit dem Mauszeiger darüber, um einen Ton bis zu seiner Zone zu verfolgen.
*   **Waveform**: Helligkeit des Abzugs über die Bildbreite.
*   **Parade**: Rot, Grün und Blau nebeneinander. Ein graues Motiv liegt in allen drei auf einer Höhe. **Parade-Überlagerung** legt die drei in einem Diagramm übereinander.
*   **Vektorskop**: die Farben des Abzugs rund um einen Mittelpunkt. Eine Gruppe neben der Mitte ist ein Farbstich.

**Log** zeigt kleine Bereiche, wie Beschneidung.

**Analyse-Überlagerung** (die Schaltfläche mit dem kleinen Rahmen): das Diagramm auf dem Bild, solange die Karte geschlossen ist.

#### Beschneidung

Dreiecke warnen vor reinem Schwarz oder reinem Weiß im Abzug. **Beschneidungs-Überlagerung** (die Schaltfläche mit den Streifen) markiert diese Stellen im Bild. **Zonen-Hervorhebung** (die Marker-Schaltfläche) zeigt nur die Zone unter dem Mauszeiger im Bild.

#### Zonen und Zonenplatzierung

Der **Stufenkeil** unter der Kurve druckt 21 Graustufen; weiße Marken umschließen die Stufen, die sich noch unterscheiden. Tonwerte außerhalb werden ohne Zeichnung abgezogen und sind im Diagramm eingefärbt. Der **Zonenstreifen** zeigt, wie viel vom Bild in jede Zone fällt, von 0 (Schwarz) bis X (Weiß). Doppelklicke darauf (oder drücke `Shift+Z`) für die **Zonen-Überlagerung**, die das Bild nach Zonen einfärbt.

Klicke auf eine Zone im Streifen, dann auf eine Stelle im Bild, und diese Stelle wird in dieser Zone abgezogen. Ein Pin setzt die Abzugsdichte, ein zweiter auch die ISO-R-Gradation. **Zonen platzieren** (oder Enter) übernimmt das Ergebnis, `Esc` bricht ab.

#### Messwerte

Die Zeile unter dem Diagramm enthält die ersten **Messwerte**; ihr Pfeil öffnet die übrigen. Bernstein ist eine Warnung. Bewege den Mauszeiger darüber für Details.

**Filmbasis** (das Fadenkreuz): Klicke auf den klaren Film zwischen den Bildern, um die Basis festzulegen, von der die Messwerte messen.

*   **Negativ**: flach, normal oder kontrastreich, mit seinem Dichteumfang (Δ).
*   **Mitteltöne**: helles (positiv) oder dunkles (negativ) Bild, in Blenden.
*   **Schwarz**, **Weiß**: Anteil des Negativs, der ohne Zeichnung abgezogen wird.
*   **Beschneidung**: Anteil des Abzugs in reinem Schwarz, dann in reinem Weiß.
*   **Scan-Beschneidung**: Anteil jedes Kanals am Maximum des Scanners. Keine Bearbeitung behebt das. Belichte den Scan niedriger.
*   **Reparatur**: Anteil des Bildes, den die Staubentfernung neu geschrieben hat.
*   **Gamut**: Anteil, den der Proof-Drucker nicht drucken kann, solange du einen Softproof nutzt.

<!-- panel:basic src:24d3a440 -->
### Einfach: die Regler, die die meisten Bilder brauchen

Der erste Tab unter **Bild**. Jeder Regler hier ist derselbe wie auf seiner eigenen Karte, eine Änderung erscheint also an beiden Stellen.

*   **Auto**: NegPy stellt Helligkeit und Kontrast für jedes Bild ein (Auto-Dichte und Auto-Gradation zusammen).
*   **WB wählen**: Klicke im Bild auf etwas, das grau sein soll. NegPy korrigiert die Farbe.
*   **Probestreifen**: legt hellere, dunklere, weichere und härtere Versionen rund um dein Foto. Klicke auf die Version, die dir gefällt.
*   **Auto-Zuschnitt**: findet die Kanten des Bildes und schneidet darauf zu.
*   **Abzugsdichte**: wie hell oder dunkel der Abzug ist. Niedriger ist heller.
*   **ISO-R-Gradation**: der Kontrast. Eine kleinere Zahl gibt mehr Kontrast.
*   **Temperatur**: macht das Bild wärmer oder kühler.
*   **Farbstofftrennung**: Farbstärke im Abzug. 1 ist unverändert.
*   **Schärfen**: macht Details schärfer.
*   **Papier**: das Papier, auf das das Bild abgezogen wird.

Wenn sich dieser Tab öffnet, gehen die Karten Filterung, Ton und Papieransprache zurück auf **Global**. So ändern diese Regler das ganze Bild.

<!-- panel:autocrop src:ddc1a630 -->
### 4.1 Zuschnitt

Wähle den Teil des Bildes, der bleibt, von Hand oder mit dem Auto-Zuschnitt.

*   **Zeichnen**: Ziehe einen Zuschnitt auf das Bild. Ziehe an einer Ecke, um die Größe zu ändern, im Inneren, um ihn zu verschieben, oder außerhalb des Rahmens, um ihn zu drehen. `Enter` oder **Fertig** behält den Zuschnitt, `Esc` stellt den vorherigen Zuschnitt wieder her. Auf einem gedrehten oder geneigten Bild endet der Zuschnitt am Rand des Scans. Das **×** entfernt einen gezeichneten Zuschnitt. Beim Zeichnen wird der Auto-Zuschnitt ausgeschaltet.
*   **Auto-Zuschnitt** (auch in der Leiste des Tabs Geometrie): findet die Ränder des Bildes und schneidet darauf zu. Er sucht nur einmal: Wenn du das Bild drehst oder neigst, geht der Zuschnitt mit. Um neu zu suchen, schalte Auto-Zuschnitt aus und wieder ein.
*   **Verhältnis**: die Form des Zuschnitts, zum Beispiel `3:2` oder `1:1`, passend zum Bild gedreht. **Frei** nutzt die Form, die NegPy findet, und du kannst jeweils eine Seite ziehen. **Erkennen** wählt die nächste Standardform.
*   **Hilfslinien**: Kompositionslinien, zum Beispiel Drittel, während du zeichnest. Die Dreh-Schaltfläche dreht sie.
*   **Modus** (Falte Auto-Zuschnitt-Einstellungen): **Nur Bild** schneidet auf das Bild zu. **Filmrand** behält den ganzen Film mit Rand und Perforation.
*   **Zuschnitt-Versatz** und **Randbeschnitt** (Falte unter Modus): verschieben den Zuschnitt nach innen (positiv) oder außen (negativ) gegenüber dem gefundenen Rand und legen fest, wie weit er in den Filmrand schneidet (Nur Bild). 0% hält am Filmrand an, 100% am Bildrand. Über 100% schneidet ins Bild, um einen weißen Rand zu entfernen.
*   **Erst ausrichten**: richtet das Bild an seinen Filmkanten aus, bevor der Auto-Zuschnitt es zuschneidet.
*   **Nach Zuschnitt aufrichten**: dreht das Bild nach dem Auto-Zuschnitt aufrecht. Ein von Hand gedrehtes Bild bleibt unverändert.
*   **Alle Bilder zuschneiden** (Nur Bild): schneidet alle Bilder zusammen zu. Klare Bilder helfen unklaren, und gezeichnete Zuschnitte bleiben.

Der Auto-Zuschnitt braucht die Scannerlichtquelle oder den Halter als hellsten Teil des Scans. Er lässt ein Bild unverändert, wenn das Bild so hell ist wie die Lichtquelle oder das nächste Bild einen großen Teil einer Seite füllt. Schneide ein solches Bild von Hand zu oder nutze **Filmrand** und schneide nach innen.

<!-- panel:geometry src:00371d01 -->
### 4.2 Geraderichten

Drehe das Bild und richte es gerade aus.

*   **Drehen** und **Spiegeln**: drehen das Bild um eine Vierteldrehung oder spiegeln es. Die Werkzeugleiste hat **Drehen**, das Menü **⋯** hat beides.
*   **Auto-Aufrichten**: dreht das Bild oder alle ausgewählten Bilder in Vierteldrehungen aufrecht. Ein Bild ohne klares Oben bleibt, wie es ist; **Auto-Aufrichten unsicher** im Bogenfilter zeigt nur diese Bilder. **Rolle aufrichten** (Karte Einrichtung im Rollen-Tab) dreht jedes Bild.
*   **Ausrichten**: Zeichne eine Linie entlang des Horizonts oder einer senkrechten Kante. Das Bild dreht sich, bis die Linie gerade ist.
*   **An Film ausrichten** (auch in der Leiste des Tabs Geometrie): richtet das Bild an den Kanten des Films aus. Der Bildinhalt zählt dabei nicht. Ein schief fotografiertes Bild bleibt also schief.
*   **Feindrehung**: dreht das Bild in kleinen Schritten. Positiv ist im Uhrzeigersinn. Ein gezeichneter Zuschnitt schrumpft, damit er im Scan bleibt, auch bei Neigung und Schwenkung. Er wächst wieder, wenn du zurückdrehst, bis du NegPy schließt.
*   **Neigung** und **Schwenkung** (Falte): richten ein Gebäude aus, das von unten fotografiert wurde (Neigung), oder eine Wand, die von der Seite fotografiert wurde (Schwenkung). **Linien zeichnen** setzt beide aus Linien entlang der vier Filmkanten.
*   **Leere Ecken zuschneiden**: schneidet die leeren Ecken ab, die Drehung, Neigung und Schwenkung hinterlassen.

NegPy dreht außerdem jedes neue Foto einmal aufrecht, wenn du es zum ersten Mal lädst. NegPy merkt sich das Ergebnis und verwendet es bei jedem Öffnen und Exportieren. Das zählt nicht als Bearbeitung, das Foto folgt also weiter deinen Vorgaben. Ein Foto, das du bearbeitet oder gedreht hast, bleibt, wie es ist. Zum Abschalten schalte **Neue Fotos aufrichten** in Einstellungen → ML-Modelle aus.

Auto-Aufrichten braucht ein kleines Modell (43 MB). NegPy bietet den Download an, wenn es das Modell zum ersten Mal braucht. Unter Einstellungen → ML-Modelle gibt es auch das Modell **Lite**: Der Download ist kleiner (10 MB) und es ist auf den meisten Computern schneller, ist sich aber bei ein paar mehr Fotos nicht sicher.

Schneide vor einer starken Neigung oder Schwenkung zu. Sonst kann der Filmrand ins Bild kommen und den Abzug abdunkeln. Objektivverzeichnung korrigierst du unter **Optik** ([§10.7](#107-optics)).

<!-- panel:tone src:fe45925b -->
### 5.1 Tonwerte: Helligkeit und Kontrast

Wie hell oder dunkel der Abzug ist und wie viel Kontrast er hat.

*   **Abzugsdichte**: wie hell oder dunkel der Abzug ist (die Belichtungszeit in der Dunkelkammer). Niedriger ist heller.
*   **ISO-R-Gradation**: Kontrast (die Papiergradation in der Dunkelkammer). Eine niedrigere Zahl gibt mehr Kontrast. Etwa 110 ist normal.
*   **Auto** (der Zauberstab, auch in der Leiste des Tabs Belichtung): **Auto-Dichte** und **Auto-Gradation** stellen Helligkeit und Kontrast für jedes Bild ein, damit eine Rolle gleichmäßig abgezogen wird. Ein Regler zeigt dann den automatischen Wert: Bewege ihn zum Anpassen, doppelklicke darauf für den Rückweg. Ein Rechtsklick auf den Zauberstab schaltet beide ein oder aus. Das Auto-Menü enthält außerdem:
    *   **Zielwerte festlegen…**: die Helligkeit und den Kontrast, die Auto anstrebt.
    *   **Auto-Dichte/Gradation fixieren**: behält die automatischen Werte dieses Bildes und schaltet Auto dafür aus.
    *   **Schwarz halten**: Wenn du die Schatten aufhellst, bleiben die tiefsten Schwarztöne schwarz.
*   **Probestreifen** (`Shift+T`): Versionen rund um dein Foto, nach unten dunkler und nach rechts kontrastreicher. Klicke auf eine, um dorthin zu gehen, und drücke dann **Behalten**.
*   **Schattendichte** / **Lichterdichte** (Falte unter Abzugsdichte): dunkeln nur die Schatten oder nur die Lichter ab oder hellen sie auf.
*   **Schattengradation** / **Lichtergradation** (Falte unter ISO-R-Gradation): Kontrast nur in den Schatten oder nur in den Lichtern.
*   **Weißpunkt** / **Schwarzpunkt**: wie früh die hellen Bereiche Weiß und die dunklen Bereiche Schwarz erreichen. Höher macht dieses Ende heller, niedriger macht es dunkler.
*   **Druckhilfen** (Falte):
    *   **Vorbelichtung**: bringt Details in den hellsten Bereichen zurück.
    *   **Diffusion**: ein weiches Glühen. Dunkle Bereiche breiten sich in helle aus.
    *   **Kontrastmaske**: öffnet große dunkle Bereiche, hält große helle zurück und erhält feine Details. In der Dunkelkammer entsteht dieser Effekt mit einer weichen, unscharfen Maske auf dem Negativ. Beim digitalen Abzug erreichen Fujifilm-Frontier-Scanner mit HyperTone einen ähnlichen Effekt. Bereiche weit vom mittleren Grau ändern sich am meisten, daher ändert sich ein kontrastarmes Bild wenig.
*   **Global / R / G / B**: R, G oder B wendet die Gradationen und die Punkte nur auf eine Farbe an, für einen Farbstich, der in Schatten und Lichtern unterschiedlich ist.

<!-- panel:color src:cab0204d -->
### 5.2 Filterung: Farbabgleich

Korrigiert die Farbe des Abzugs, wie die Farbfilter eines Vergrößerers in der Dunkelkammer. **Global / Schatten / Lichter** wendet die Farbregler auf das ganze Bild an oder vor allem auf seine dunklen oder hellen Teile.

*   **WB wählen**: Klicke im Bild auf etwas, das grau sein soll. NegPy korrigiert die Farbe so, dass es grau wird.
*   **Temperatur**: macht das Bild wärmer oder kühler.
*   **Cyan / Magenta / Gelb**: verschieben die Farbe zwischen Cyan und Rot, Magenta und Grün oder Gelb und Blau.
*   **Ring-around** (`Shift+F`): legt sechs leicht unterschiedliche Farben rund um dein Foto. Klicke auf die Version, die richtig aussieht, und drücke dann **Behalten**. Es kann das ganze Foto ändern oder vor allem Schatten oder Lichter.
*   **Farbstichentfernung**: entfernt einen Farbstich, der in den dunklen und hellen Teilen des Bildes unterschiedlich ist. Der Start liegt bei 0,5 (halb) bei Farbnegativen und bei 0 bei Dias. Blätter, Himmel und Wasser gelten nicht als grau und behalten ihre Farbe.
*   **Filter**: ein Farbfilter, wie er bei Schwarzweißfilm vor dem Kameraobjektiv sitzt. Er erscheint nur bei einem Farbnegativ oder Farbdia in S/W, und ersetzt die Regler darüber. Jeder Filter dunkelt die Farben ab, die seiner eigenen gegenüberliegen. Gelb #8, Tiefgelb #15, Orange #21 und Rot #25 machen einen blauen Himmel Schritt für Schritt dunkler. Rot macht außerdem Blätter dunkel und Haut blass. Gelbgrün #11 und Grün #58 machen Blätter heller und Haut dunkler. Keiner gibt den Look eines normalen Schwarzweißfilms.

<!-- panel:paper src:2c033dcc -->
### 5.3 Papierverhalten: das Papier

Das Papier, auf das das Bild abgezogen wird, und wie es Licht in Tonwerte von Schwarz bis Weiß umsetzt.

*   **Papier**: das Abzugspapier. Ein echtes Papier legt Kontrastkurve und Farben nach den Daten seines Herstellers fest. **Digital (Adobe RGB)**, der Standard, ist ein ideales Papier. **Digital (Pakon)** hat die Farben eines Pakon-Laborscanners. **Digital (Frontier)** hat die Farben und die Kontrastkurve eines Fujifilm-Frontier-Laborscans. **Digital (Nikon Scan)** hat die von Nikon Scan, der Software der Nikon-Coolscan-Filmscanner.
*   **Papier-Probestreifen** (die gestreifte Schaltfläche): zieht dein Foto auf jedem Papier ab, in den Gruppen der Liste „Papier“. Klicke auf ein Papier, um es zu verwenden, und drücke dann **Behalten**. Ein Doppelklick macht beides.
*   **Farbstofftrennung**: Farbstärke im Abzug. 1 ist unverändert. **Trennungsdämpfung** legt mehr von der Änderung auf matte Farben und weniger auf kräftige. **Chroma** im Tab Look ändert stattdessen alle Farben gleichmäßig.
*   **Papierweiß**: zeigt das Weiß von echtem Papier, etwas dunkler als reines Weiß.
*   **Papierschwarz**: zeigt das Schwarz von echtem Papier, etwas heller als reines Schwarz.
*   **Kurvenform** (Falte):
    *   **Snap**: Kontrast der Mitteltöne. Schwarz und Weiß bewegen sich nicht.
    *   **Fuß**: formt, wie die Schatten ins Schwarz übergehen. Positiv macht den Übergang weicher und öffnet die Schatten, negativ macht ihn härter. Schwarz bleibt, wo es ist.
    *   **Schulter**: formt, wie die Lichter ins Weiß übergehen. Positiv macht den Übergang weicher, negativ macht ihn härter, wobei Details verloren gehen können. Weiß bleibt, wo es ist.
*   **Global / R / G / B**: R, G oder B wendet die Kurvenregler auf eine Farbschicht an.

<!-- panel:local src:bc90ca3f -->
### 5.4 Abwedeln & Nachbelichten: Bereiche aufhellen oder abdunkeln

Zeichne eine Form. Nur dieser Bereich wird dann heller (Abwedeln) oder dunkler (Nachbelichten). Ein Dia nutzt diese Karte nicht, aber seine Masken bleiben erhalten.

*   **Zeichnen**: Klicke, um Punkte zu setzen. Schließe die Form mit Doppelklick, `Enter` oder einem Klick nahe am Startpunkt. Ziehe einen Punkt, um ihn zu verschieben. Klicke auf ein "+" an einer Kante, um einen Punkt hinzuzufügen. Klicke mit der rechten Maustaste auf einen Punkt, um ihn zu löschen.
*   **Oval**: Ziehe ein Oval auf. Mit seinen Griffen verschiebst, streckst und drehst du es.
*   **Abdeckkarte**: eine Nachbelichtung, die ausläuft, wie eine Karte, die über das Papier bewegt wird. Ziehe von der Kante mit voller Stärke (durchgezogene Linie) bis dorthin, wo sie endet (gestrichelte Linie).
*   **Maskenliste**: Klicke auf eine Maske, um sie auszuwählen. Mit den Symbolen schaltest du sie ein oder aus, kehrst sie um (wirkt überall außer innerhalb), zeigst ihren Umriss oder löschst sie. Die Regler für die ausgewählte Maske erscheinen unter der Liste.
*   **Nachbelichten**: Positiv dunkelt den Bereich ab, negativ hellt ihn auf. Die Einheit sind Blenden: +1 verdoppelt das Licht.
*   **Kantenweichheit**: wie weich die Kante ist.
*   **Gradation**: Kontrast innerhalb der Maske. Negativ gibt mehr Kontrast.
*   **Vorbelichtung**: holt Zeichnung in hellen Bereichen innerhalb der Maske zurück, wie ein Preflash.
*   **Filterung** (Falte): **Cyan**, **Magenta** und **Gelb** ändern die Farbe nur innerhalb der Maske, zusätzlich zur Karte Filterung. Mehr Gelb wärmt einen blauen Schatten. Schwarzweiß verwendet sie nicht.
*   **Tonwertgrenze**: **Lichter** oder **Schatten** lässt die Maske nur auf Töne wirken, die heller oder dunkler sind als der **Tonwertbereich** (0 ist Schwarz, V mittleres Grau, X Weiß). Eine Himmelsnachbelichtung endet dann an der Horizontlinie. **Tonwertübergang** legt fest, wie allmählich sie einsetzt.

**Abzugsnotizen** (`Shift+N`) markieren die Masken mit ihren Nummern und Werten im Bild, wie Notizen eines Druckers im Labor.

<!-- panel:lab src:83649d68 -->
### 6.1 Lab: Farbe und Detail

Die Anpassungen, die ein Lab-Scanner nach dem Abzug vornimmt.

*   **Chroma**: Farbstärke. 1 ist unverändert, 0 ist Schwarzweiß.
*   **Hautschutz**: verhindert, dass Hauttöne zu farbstark werden.
*   **Chroma-Entrauschen**: entfernt farbige Punkte. Das Filmkorn bleibt. Bei Farbfilm ist es auf 2,5 eingeschaltet.
*   **Schärfen**: schärft Details ohne farbige Kanten. Die Falte enthält **Methode** (Unsharp Mask macht Kanten klarer, Dekonvolution macht die Unschärfe des Scanners rückgängig), **Radius** (die Größe des Details in exportierten Pixeln; beurteile ihn in der **Exportgröße** oder mit der **Kornschärfe-Lupe**) und **Maskierung** (schärft nur Kanten, damit Himmel und Haut glatt bleiben).
*   **Auto-Maskierung** (der Zauberstab neben Methode, auch in der Kopfzeile des Tabs): stellt die Maskierung aus dem Korn jedes Bildes ein. Die Maskierung zeigt den verwendeten Wert, und ein Ziehen verschiebt ihn von dort nach oben oder unten. Ein Export misst das Korn in seiner eigenen Größe neu.
*   **CLAHE**: lokaler Kontrast, um Details hervorzuheben. Hohe Werte können unnatürlich wirken.
*   **Kornreduzierung**: glättet das Filmkorn und erhält Kanten. Sie misst das Korn jedes Scans, daher passt ein Wert zu jedem Film und Scanner. Bei 100 % Zoom ist die Wirkung zu sehen. Ohne GPU-Beschleunigung verwenden Sie **Exportgröße** oder die **Kornschärfe-Lupe**. Bei 0 ist sie aus.
*   **Glühen** (Falte Effekte): ein weiches Glühen um helle Bereiche, wie der Weichzeichner eines Minilab-Scanners.
*   **Lichthof** (Falte Effekte): ein rotes Glühen um helle Bereiche, wie es manche Filme zeigen.

<!-- panel:altproc src:7e43d656 -->
### 6.2 Alternative Verfahren

Historische Abzugsverfahren für S/W-Negative. Bei anderem Film erscheint diese Karte nicht. Wähle **Ohne**, **Lith**, **Cyanotypie** oder **Sabattier-Effekt**. Es erscheinen nur die Regler dieses Verfahrens.

#### Lith

Cremige, warme Lichter und harte, tiefe Schwärzen. Das Papier unter Papierverhalten bestimmt die Farbe. Auf einem Lith-Abzug wirken nur die Toner Selen und Gold.

*   **Belichtung**: mehr gibt wärmere, farbigere Lichter und weichere Töne.
*   **Abbruchpunkt**: wann der Abzug den Entwickler verlässt. Höher gibt tiefere, kältere Schwärzen.
*   **Übergangshärte**: wie plötzlich die Schatten schwarz werden.

#### Cyanotypie

Ein blauer Abzug mit grünen Lichtern. Toner wirken hier nicht; nutze Bleichen und Tannin.

*   **Sensibilisator**: **Klassisch** gibt ein helles Blau mit grünen Lichtern. **Neu** gibt tiefere, sauberere Blautöne.
*   **Belichtung**: mehr macht den Abzug blauer.
*   **Belichtungsumfang**: Kontrast. Ein kürzerer Umfang gibt mehr Kontrast.
*   **Bleichen**: entfernt Blau, zuerst in den Lichtern.
*   **Tannin**: färbt gebleichte Bereiche braun. Bleiche zuerst für ein volles Braun.

#### Sabattier-Effekt

Ein Lichtblitz während der Entwicklung. Die hellen Töne kehren sich zu Grau um, und entlang der Kanten zwischen Dunkel und Hell erscheinen dünne helle Linien (Mackie-Linien).

*   **Stärke**: die Dauer des Blitzes. Über 1 kehren sich die hellen Töne um.
*   **Zweitbelichtung**: wo die Umkehrung beginnt. Dunklere Töne bleiben, wie sie sind.
*   **Bewegung**: weniger Bewegung gibt breitere Mackie-Linien.

<!-- panel:toning src:8aa1a282 -->
### 6.3 Tonung

Toner sind chemische Bäder, die die Farbe eines S/W-Abzugs ändern. Die Splittonung gibt jedem Abzug Farbe.

**Chemische Tonung** (S/W-Negative und S/W-Dias) wirkt in der gezeigten Reihenfolge:

*   **Selen**: tiefere, kühlere Schwärzen.
*   **Sepia**: warmes Braun, von den Lichtern abwärts.
*   **Gold**: Blauschwarz. Über Sepia gibt es orangerote Lichter.
*   **Eisenblau**: blaue Schatten und marineblaue Schwärzen.
*   **Kupfer**: Rosa bis Ziegelrot. Die Schwärzen werden schwächer.
*   **Vanadium**: grüne Mitteltöne und Lichter. Die Schwärzen bleiben schwarz.

Auf einem Lith-Abzug wirken nur Selen und Gold. Auf einer Cyanotypie wirkt kein Toner.

**Splittonung** (alle Abzüge): **Schattenstärke** und **Lichterstärke** geben den Schatten und den Lichtern Farbe. **Schattenfarbton** und **Lichterfarbton** wählen die Farbe und erscheinen, sobald die Stärke über 0 liegt.

<!-- panel:retouch src:23ea2141 -->
### 7.1 Retusche: Staub, Haare, Kratzer

Entfernt Staub, Haare und Kratzer. Jede Reparatur wird aus dem sauberen Film darum herum aufgebaut.

*   **Überlagerung**: **Markiert** zeigt, was die Staubentfernung gefunden hat, stärker dort, wo ICE mehr geändert hat. **IR** zeigt den Infrarotkanal des Scans.
*   **Optische Entfernung** (auch in der Leiste des Tabs Finish): findet Staub und Haare selbst. **Flecken-Schwelle** und **Haar-Schwelle**: niedriger findet mehr, kann aber echte Details entfernen; 1 ist aus. **Größe**: der größte Staub, der entfernt wird. Um einen Bereich zu schützen, ziehe mit der rechten Maustaste darüber oder klicke mit der rechten Maustaste auf eine Markierung. Die Cursor-Schaltfläche überspringt das Rechtsklick-Menü.
*   **IR-Entfernung** (Scans mit Infrarotkanal, auch in der Leiste des Tabs Finish): findet Staub im Infrarot, wo ihn das Bild nicht zeigt. Bei neuen Coolscan-Scans ist sie zunächst an, außer bei Kodachrome. S/W wird übersprungen, weil sein Bild auch im Infrarot sichtbar ist. Der Kanal stammt aus 4-Kanal-TIFF- und DNG-Scans oder aus einer `_IR`-Datei neben dem Scan: einem TIFF oder dem RAW eines Kamerascans.
*   **Methode** (16-Bit-Farbscans als TIFF): **ICE** reinigt wie Nikon Scan. Es ist für Coolscan gemacht, vergleiche es bei anderen Scannern also mit Standard. Prüfe Kodachrome, dort kann es feine Details löschen. **Standard** ist NegPys eigene Reparatur, die Kodachrome überspringt.
*   **ICE-Schwellenwert**: niedriger entfernt schwächeren Staub, höher erhält mehr Korn. **Feines ICE** baut fast das ganze Foto neu auf. **IR-Schwellenwert** (Standard): niedriger findet mehr.
*   **Heilen**: klicke auf eine Markierung oder male über ein Haar oder einen Kratzer, um es zu reparieren. NegPy baut den Bereich unter dem Pinsel aus passendem Film in der Nähe neu auf, mit Korn. Halte den Pinsel nah am Defekt.
*   **Kratzer**: klicke Punkte entlang eines Kratzers oder Haars und drücke dann `Enter`.
*   **Linie**: klicke einmal auf einen langen, geraden Kratzer. NegPy findet und repariert dann die ganze Linie. **Linienempfindlichkeit**: niedriger findet schwächere Linien.
*   **Pinselgröße**: auch mit `Alt`+Scrollen auf dem Bild.
*   **Klonen**: kopiert Film aus einem anderen Bereich über einen Defekt, den Heilen nicht beheben kann. Der erste Klick (oder `Alt`-Klick) wählt die Quelle, danach malst du. **Quelle setzen** wählt eine neue. **Ton anpassen** übernimmt Helligkeit und Farbe um den Defekt. **Stärke** legt fest, wie stark er deckt, **Kantenweichheit**, wie weich seine Kante ist.
*   **Letzte rückgängig** und **Alle entfernen** entfernen manuelle Reparaturen. Bei eingeschaltetem Retusche-Werkzeug zeige auf eine und drücke `Entf` oder `Backspace`, oder klicke mit der rechten Maustaste darauf, um sie zu löschen.

<!-- panel:finish src:0e98fdde -->
### 7.2 Finish: Vignette, Bildbühne, Rand

Wie der Abzug präsentiert wird. Die übrigen Regler jedes Effekts erscheinen, sobald sein erster Regler nicht 0 ist.

*   **Vignette**: **Nachbelichten** dunkelt die Ränder ab (positiv) oder hellt sie auf (negativ). **Größe** legt fest, wie weit sie reicht. **Rundung** reicht von rund (0) bis zur Form des Abzugs (1).
*   **Ausgefeilte Bildbühne**: **Breite** zeichnet einen rauen schwarzen Rahmen um das Bild, wie eine im Labor breiter gefeilte Negativbühne. **Rauheit**, **Streulicht** (ein graues Glühen außerhalb des Rahmens) und **Ecken** formen ihn.
*   **Rand**: **Breite** legt ein Passepartout um den Abzug. **Unteres Gewicht** macht den unteren Rand breiter, wie bei einem Bilderrahmen. **Farbe**: **Papierweiß** passt zum Papier, **Benutzerdefiniert** nutzt eine Farbe, die du wählst.

<!-- panel:phone_preview src:257baf3f -->
### 7.3 Rollennotizen

Zeigt, was die Rollendatei über die Aufnahme sagt. Es erscheint unter den Reitern des Reiters Bild, wenn die Rolle Rollennotizen hat (§10.9).

*   **Bild**: das Bild der Rollendatei zu diesem Scan. Wähle ein anderes Bild, wenn der Scan falsch zugeordnet ist, oder **Keine**.
*   Darunter stehen Verschlusszeit, Blende, ISO und Belichtungskorrektur.
*   **Messpunkte laden**: setzt die gemessenen Stellen auf ihre geplanten Zonen (§3). Ziehe einen Pin, der sein Motiv verfehlt.
*   Mit dem Handyfoto vergleichst du den Abzug mit der Szene. Die nummerierten Marken sind die gemessenen Stellen. Ziehe die Leiste über dem Panel, um das Foto zu vergrößern.

<!-- panel:favourites src:fa8109e1 -->
### Favoriten

Die Regler, die du am meisten nutzt, an einem Ort. Es sind dieselben Regler wie auf ihren eigenen Karten.

*   **Favoriten bearbeiten** (das Regler-Symbol im Kopf der Karte): schalte links Regler ein, ziehe sie rechts in die gewünschte Reihenfolge und klicke auf **Anwenden**.

<!-- panel:presets src:dddcf470 -->
### Vorgaben

Gespeicherte Einstellungen, die du auf andere Bilder anwenden kannst.

*   **Anwenden…** (oder Doppelklick auf eine Vorgabe): wendet die ausgewählte Vorgabe auf dieses Bild, die gewählten Bilder oder die ganze Rolle an. Ohne geöffnetes Bild setzt sie nur die Einstellungen, die in die nächste geöffnete Datei übernommen werden.
*   **Speichern…**: wähle, welche der aktuellen Einstellungen du als neue Vorgabe behältst. Eine Vorgabe kann die Einstellungen für Zuschnitt und Optik mit dem Flat-Field-Profil enthalten, aber nie Zuschnitt, Drehung oder Spiegelung eines einzelnen Bildes. Ohne geöffnetes Bild behältst du die Einstellungen, die in die nächste geöffnete Datei übernommen werden.
*   **Stift** und **Papierkorb**: bearbeiten oder löschen die ausgewählte Vorgabe.

<!-- panel:work_prints src:6d4f4720 -->
### Arbeitsabzüge

Ein **Arbeitsabzug** ist eine Version dieses Bildes, die du unter einem Namen behältst, wie die Probeabzüge auf dem Weg zum fertigen Abzug.

*   **Arbeitsabzug speichern…** (`Ctrl+Shift+S`) behält die aktuelle Bearbeitung.
*   **Klicke** auf einen Arbeitsabzug, um ihn zu verwenden. `Ctrl+Z` geht zurück.
*   **⋮** oder Rechtsklick: **Mit dieser Version vergleichen**, **Diese Version exportieren…**, **Umbenennen…** oder **Löschen…**. **Mit dieser Version vergleichen** öffnet **Vorher / Nachher** mit dem Arbeitsabzug links.
*   **Metadaten laden** (zuerst aus): stellt auch die mit dem Arbeitsabzug gespeicherten Metadaten wieder her.

<!-- panel:edit_history src:59f9ee38 -->
### Bearbeitungsverlauf

Jede Änderung, die du gemacht hast, die neueste oben (die letzten 100). **Jetzt** markiert den aktuellen Stand. Nach einem Rückgängig erscheinen spätere Schritte als **Rückgängig gemacht**, bis zu deiner nächsten Bearbeitung. Klicke auf einen Schritt, um dorthin zurückzugehen. **⋮** oder Rechtsklick → **Diese Version exportieren…** exportiert einen früheren Stand. **Mit diesem Schritt vergleichen** öffnet **Vorher / Nachher** mit diesem Schritt links, auf deinem aktuellen Zuschnitt. Drücke `\`, um den Vergleich zu schließen.

<!-- panel:film src:5697c73c -->
### 10.1 Einrichtung

Was der Film ist und wie du ihn gescannt hast. Diese Angaben bestimmen, welche Karten und Regler erscheinen.

*   **Farbe / S/W / Dia**: Farbnegativ (C-41), ein Schwarzweißabzug oder Dia (E-6 und ähnlich). S/W druckt jedes Negativ in Schwarzweiß. Bei einem Farbnegativ bietet die Karte Filterung dann einen Kontrast-Filter.
*   **Positiv** (nur Dia): für eine Datei, die schon ein Positiv ist, etwa ein gescannter Abzug oder der Export einer anderen App. NegPy überspringt dann Inversion und Messung. Ein Dia, das keine Kamera-RAW ist, etwa ein TIFF, JPEG, JXL, ein Scanner-DNG oder ein Pakon-, Noritsu-, Coolscan- oder Flextight-Scan, startet als Positiv. Eine HDR-Zusammenführung oder ein Stitch solcher Dateien startet auch als Positiv. Für einen verblassten Scan nutze die Karte Ausbleichrestaurierung.
*   **S/W-Dia** (nur Dia): zeigt das Dia in Schwarzweiß, für S/W-Umkehrfilm wie Scala. Ein Farbdia bekommt dann den Filter.
*   **Kodierung** (Positiv, TIFF): wie die Werte das Licht kodieren. **Auto** liest das ICC-Profil der Datei, sonst gilt linear über 8 Bit und sRGB bei 8 Bit. **Linear** ist die lineare Ausgabe eines Scanners, etwa Nikon Scan mit ausgeschaltetem Farbmanagement. **2.2** ist ein Gamma von 2,2 in Adobe-RGB-Primärfarben. Wähle Linear oder 2.2 passend zur Scansoftware.
*   **Gescannt mit** (Klappbereich): womit du dieses Bild gescannt hast.
*   **Kamera / Filmscanner**: womit dieses Bild gescannt wurde, aus der Datei gelesen, bis du eine Wahl triffst. Eine Wahl legt auch den Scanner im Scan-Reiter fest. Ist kein Bild geöffnet, richtet sie den nächsten Scan ein.
*   **Weißlicht / Schmalbandlicht** (nicht für ein S/W-Negativ): das Licht hinter dem Negativ, etwa ein Leuchtkasten (weiß) oder ein Scanlight (schmalbandig). Eine Wahl ist auch das Licht für neue Dateien.
*   **Weißabgleich** (Kamera): **Kamera-WB** nutzt den Weißabgleich der Kamera. **Linear-RAW** dekodiert neutral, für schmalbandiges Licht. Kamera und Licht stellen ihn ein.
*   **Für ganze Rolle nutzen**: gibt jedem Bild der Rolle die Angaben dieses Bildes.
*   **Rolle aufrichten**: dreht jedes Bild aufrecht (§4.2).

Jedes Bild behält seine eigenen Angaben, sodass eine Rolle Bilder von Kamera und Filmscanner mischen kann. Eine Wahl ändert die ausgewählten Bilder und behält ein Papier, das du gewählt hast.

Eine Kamera zeigt Raw-Dekodierung und Optik. Mit Schmalbandlicht zeigt sie auch Trichrom und Kalibrierung.

<!-- panel:assembly src:399d592c -->
### 10.2 Bildzusammenstellung

Wie aus Dateien Bilder werden. Jede Rolle behält hier ihre eigenen Einstellungen.

#### Trichrom

Für eine Kamera mit Schmalbandlicht, die von jedem Bild drei Aufnahmen macht: Rot, Grün und Blau.

*   **Trichrom-Modus**: fügt die drei Aufnahmen zu einem Farbbild zusammen. Aufnahmen werden nach Aufnahmezeit (oder Dateiname) gruppiert, also mache die drei Aufnahmen jedes Bildes direkt nacheinander. Aufnahmen, die sich nicht gruppieren lassen, bleiben einzeln.
*   **Belichtungen zusammenführen (Trichrome)** (Symbol mit zusammenlaufenden Pfeilen oder Rechtsklick): wähle die drei Aufnahmen eines Bildes, um sie zusammenzuführen. NegPy erkennt, welche Aufnahme Rot, Grün und Blau ist.
*   **Trichrome bearbeiten…**: wähle die drei Aufnahmen des aktuellen Bildes von Hand. **Kanäle ausrichten** richtet sie aus, um Farbsäume zu entfernen. **Trichrome aufteilen** (Symbol mit auseinanderlaufenden Pfeilen oder Rechtsklick) trennt sie wieder.
*   **Bild als TIFF-Negativ zusammenführen…** (Rechtsklick): speichert ein Tripel oder einen Stitch als ein TIFF neben seiner ersten Quelldatei, mit seiner Bearbeitung. Eine Option verschiebt die Quelldateien in den Papierkorb.

#### Halbformat

**Halbformat-Modus** teilt jeden Scan für Halbformatkameras in zwei Bilder. Jede Hälfte hat ihre eigene Bearbeitung. Jede Rolle behält ihre eigene Einstellung. Ohne geöffnete Rolle gilt sie für Bilder ohne Rolle bis **Alle entladen**, und **Deine letzte Sitzung wieder öffnen** behält sie. Sie ist ausgegraut, solange ein Bild aus einer Rolle geladen ist, weil dieses Bild seiner eigenen Rolle folgt.

*   **Anpassen…**: ziehe den weißen Kasten für den Zuschnitt und die orange Linie für die Teilung. **Teilungsrichtung** und **Schnittbreite** legen die Lücke fest, **Automatisch erkennen** findet sie neu, und **Anwenden** speichert für dieses Bild, die Auswahl oder alle Bilder.
*   **Alle erkennen**: findet die Teilungen auf jedem Scan neu.
*   **Teilung aufheben** (bei einem geteilten Bild): macht es wieder zu einem Bild und löscht die Bearbeitungen beider Hälften.

Klicke mit der rechten Maustaste auf eine Hälfte für **Teilung für dieses Bild anpassen…** und **Teilung auf Rollenstandard zurücksetzen**. Wenn du Halbformat ausschaltest, bleiben bearbeitete Hälften als **Diptychon** nebeneinander. Schalte es wieder ein, um sie zu bearbeiten.

<!-- panel:baseline src:ebbcb8c7 -->
### 10.3 Rollenanalyse

Misst die ganze Rolle einmal und teilt das Ergebnis, damit die Bilder eines Films gleich abgezogen werden. NegPy misst die Rolle und jede Szene selbst, sobald Bilder dazukommen, und erneut, wenn sich ein Zuschnitt oder eine Messeinstellung ändert. Kein Bild nutzt eine Basislinie, bis du einen Mittelwert einschaltest.

*   **Mittelwert verwenden**: Ein Rechtsklick auf einen der drei schaltet alle Mittelwerte ein oder aus. **Luma** nutzt Schwarz- und Weißpunkt der Rolle, **Farbe** die Farbbalance der Rolle und **Farbstich** (Farbnegative) die Graubalance der Rolle für die Farbstichentfernung. Bei aktivem Farbstich behält ein Bild unter anderem Licht etwas von diesem Licht, wie bei einem Frontier-Abzug. Ein Magenta-Stich bleibt, ein warmer oder grüner Stich bleibt teilweise, und ein blauer Stich verschwindet. Mit Luma und Farbe wird die Rolle gleichmäßig abgezogen. Sind beide aus, wird jedes Bild einzeln gemessen.
*   **Basislinie** (Zeile unter den Mittelwerten): zeigt, woher die Basislinie stammt (Rolle, Szene oder Bild). Sie warnt, wenn keine vorhanden ist, wenn sie veraltet ist oder wenn die Farbe dieses Bildes stark vom Durchschnitt abweicht.
*   **Rolle analysieren**: misst jedes sichtbare Bild außerhalb einer Szene, speichert den Durchschnitt als Basislinie der Rolle und schaltet die Mittelwerte für die Rolle ein, sodass auch neue Bilder sie nutzen. Zuerst schneidet es die Bilder zu, die auf den Auto-Zuschnitt warten. Bilder, die stark von den anderen abweichen, werden ausgelassen und behalten ihre eigene.
*   **Anderer Basiswert** (Klappbereich): **Dieses Bild nutzen** macht die eigene Messung dieses Bildes zur Basislinie der Rolle; Farbstich schaltet sich aus. **Andere Rolle** übernimmt die gespeicherte Basislinie einer anderen Rolle.
*   **Szenen**: Gruppen von Bildern mit eigener Basislinie ([Szenen](#scenes)). Klicke auf eine Szene, um ihre Bilder auszuwählen. Ihr Menü **⋮** enthält **Szene analysieren…**, **Szene umbenennen…** und **Szene löschen…**.
*   **Erkennen**: findet die Gruppen von Bildern unter anderem Licht als die Rolle und zeigt sie auf dem Leuchttisch. Jede Gruppe wartet unter deinen Szenen. Um eine Gruppe zu ändern, ziehe Bilder auf eine andere Gruppe oder auf ein Bild ohne Szene, um sie auszuschließen. Rechtsklick › **Szene** macht dasselbe. Gib ihr einen Namen und **Übernehme** sie als Szene mit eigener Basislinie, oder **Verwirf** sie.

<!-- panel:process src:dbdec75e -->
### 10.4 Messung: Negativ → Positiv

Um ein Negativ in ein Positiv umzuwandeln, misst NegPy die dunkelsten und hellsten Stellen (Schwarz- und Weißpunkt) und die Farbe des Films. Diese Regler bestimmen, was NegPy misst.

*   **Allein messen**: nimmt dieses Bild oder jedes ausgewählte Bild vom Mittelwert der Rolle oder Szene und misst es allein, aus seinem aktuellen Zuschnitt.
*   **Region zeichnen**: Zeichne einen Bereich, dann misst NegPy nur diesen Bereich. Doppelklicke hinein oder drücke `Enter` zum Bestätigen. `Esc` stellt die vorherige Region wieder her. **×** löscht sie.
*   **Analysepuffer**: ignoriert beim Messen einen Rand um das Bild, damit Filmkanten und Halter nicht zählen.
*   **Beschneidung**: wie viel des Abzugs reines Schwarz oder reines Weiß ist.
*   **Grenzen sperren**: behält Schwarz- und Weißpunkt dieses Bildes, auch wenn sich der Zuschnitt oder die Rollenanalyse ändert.
*   **Luma-Bereichsbeschnitt** (Klappbereich): wie eng Schwarz und Weiß gesetzt werden. Positive Werte geben mehr Kontrast, für dichte oder verschleierte Negative. Negative Werte erhalten mehr Details in Schatten und Lichtern.
*   **Farbbeschnitt** (Klappbereich): wie eng die Farbbalance gesetzt wird.
*   **Dmin** / **Dmax** (Klappbereich Von Hand wählen): für ein Bild, das NegPy schlecht misst. Klicke **Dmin**, dann die Filmbasis oder den tiefsten Schatten, um den Schwarzpunkt zu setzen. Klicke **Dmax**, dann das hellste Licht, um den Weißpunkt zu setzen. Jedes **×** löscht seinen eigenen Punkt. Beide sind aus, solange das Bild auf dem Rollenmittelwert druckt.

Ein **Dia** braucht keine Umkehrung: Die Tonwertregler formen das Bild direkt. Auto-Dichte und Auto-Gradation sind aus. Schalte sie für ein verblasstes Dia ein. Auf einem Dia legt Bereich zeichnen die Fläche fest, die Schätzen, Schleier entfernen, Farbstichentfernung, Auto-Dichte und Auto-Gradation messen. Zeichne ihn, bevor du auf Schätzen klickst. In Lightroom-Begriffen ist Belichtung die Abzugsdichte (niedriger ist heller), Kontrast die ISO-R-Gradation, und Schatten und Lichter sind die Dichte von Schatten und Lichtern.

<!-- panel:fade src:df17e8d2 -->
### 10.5 Ausbleichrestaurierung: ausgeblichene Dias

Gibt einem ausgeblichenen Dia seine Farbstoffschichten zurück. Die Karte erscheint nur bei Dias.

*   **Schätzen**: stellt Graumischung und die Erhalt-Regler ein.
*   **Umfang wiederherstellen** (Symbol neben Schätzen): an, setzt Rot-Erhalt aus dem Umfang des Bildes, und Schätzen behält ihn.
*   **Rot-Erhalt**: wie viel roter Farbstoff übrig ist. Senke den Wert, bis der Kontrast zurückkommt. Ist Umfang wiederherstellen an, behält es deine Änderung jedes Mal, wenn es Rot neu setzt.
*   **Grün-Erhalt** / **Blau-Erhalt**: dasselbe, gemessen an Rot.
*   **Schleier entfernen**: macht gelb gewordene klare Bereiche weiß und führt Schätzen erneut aus. Schalte es ein, wenn Schätzen es vorschlägt.
*   **Graumischung**: ändert, welchen Grautönen Schätzen vertraut. Ziehe den Regler, wenn die Farben nicht stimmen.
*   **Crossover**: entfernt eine Farbverschiebung zwischen Schatten und Lichtern. Ziehe ihn auf jedem Bild, oder teile den eines Bildes mit Crossover teilen.

Die Gruppe Rolle am Ende der Karte wirkt auf jedes Bild der Rolle:

*   **Rolle schätzen**: liest jedes Dia der Rolle oder die ausgewählten und gibt jedem Bild denselben Erhalt und dasselbe Umfang wiederherstellen. Dias, die sich anders lesen, etwa bei Innenlicht, zählen nicht zur Messung, übernehmen aber das Ergebnis. Jedes Bild behält seinen eigenen Crossover.
*   **Crossover teilen**: misst den Crossover auf diesem Bild und gibt ihn jedem Bild, mit der Stärke dieses Bildes. Nimm ein Bild mit klaren Grautönen in hellen und dunklen Bereichen, zum Beispiel eine Straße und weiße Kleidung. Der Rollenhinweis kann eines vorschlagen.

<!-- panel:demosaic src:b8aa5bcb -->
### 10.6 Raw-Dekodierung

Wie eine Kamera-RAW-Datei in Pixel umgewandelt wird. Wird bei einer Kamera angezeigt.

*   **Vorschau** / **Export**: die Demosaicing-Methode, die die Farben ergänzt, die ein Sensorpixel nicht sieht. **Auto** ist am Bildschirm schnell und nutzt für den Export **NegPy**. **NegPy** ist für Filmscans gemacht und gibt dem Korn sauberere Farben. **VNG** ist glatt und **PPG** schnell. **DCB** und **DHT** erhalten mehr feine Details, können aber Korn in Muster verwandeln. **AAHD** macht Kanten weicher. Es werden nur die Methoden deines LibRaw-Builds aufgeführt.
*   **Wiederherstellung** (Dias): rekonstruiert ausgebrannte Lichter in einer Kamera-RAW-Datei. **Mischen** passt zu Sonne und Himmel. **Rekonstruieren** ist stärker, kann aber die Farbe falsch treffen. Ein neues Bild vom Filmscanner beginnt mit ausgeschalteter Wiederherstellung. Unter Wiederherstellung erscheint eine Warnung, wenn das Bild ausgefressene Lichter hat, die rosa werden können.

<!-- panel:optics src:33b2d330 -->
### 10.7 Optik

Korrekturen für Objektiv und Licht, gleich für jedes Bild, das du mit diesem Aufbau scannst. Wird bei einer Kamera angezeigt.

#### Objektivkorrektur

*   **Eingebettet**: nutzt die eigene Objektivkorrektur der Datei (DNG, Sony ARW, Panasonic RW2). **Verzeichnung** richtet gekrümmte Linien gerade und **CA** entfernt Farbsäume. Stelle sie vor dem Zuschnitt oder der Retusche ein.
*   **Verzeichnungskorrektur**: richtet Linien gerade, die nach außen (positiv) oder nach innen (negativ) wölben. Nutze die Filmkante als gerade Führung.

#### Flat-Field-Korrektur: gleichmäßiges Licht

Entfernt ungleichmäßiges Licht, zum Beispiel dunklere Ecken, mit einer Aufnahme der freien Lichtquelle.

*   **Profil**: **+** speichert eine Aufnahme der freien Lichtquelle als benanntes Profil. Die Papierkorb-Schaltfläche löscht es, und jedes Bild, das es nutzt, verliert seine Korrektur.
*   **Flat Field anwenden**: wendet das gewählte Profil auf diese Rolle an.
*   **Flat Field prüfen**: zeigt, wie gut das Profil seine eigene Aufnahme ausgleicht. Gleichmäßiges Grau ist gut. Ein Streifen oder Fleck zeigt, wo es abweicht.

Ein Bild behält sein eigenes Profil, solange es nicht seiner Rolle folgt. So kann jedes Licht und jedes Filmformat eines haben. Ein neues Kamerabild oder ein Kamerabild mit fehlendem Profil nimmt das Profil, das du zuletzt bei einem Kamerabild gewählt hast. Ein neues Bild vom Filmscanner beginnt ohne Optik-Korrekturen. Mit der Einstellung Filmscanner erscheint diese Karte nur bei einem Bild, das eine Korrektur hat.

<!-- panel:sensor src:5722a58e -->
### 10.8 Kalibrierung: Farben deines Scan-Aufbaus

Korrigiert Farbfehler, die von Lichtquelle, Kamera und Film kommen.

**Sensor-Farbvermischungsprofil** (eine Einzelbelichtung bei schmalbandigem Licht, Lineares RAW): entfernt die Farbvermischung zwischen den Kanälen des Sensors. Führe nach einer Änderung die **Rollenanalyse** erneut aus.

*   **Profil**: das Sensor-Farbvermischungsprofil. Eigene `.toml`-Profile gehören in `<Documents>/NegPy/sensor/`.
*   **Methode**: **Zweiskalig** (Standard) entfernt den Mischanteil und verhindert Sprenkel bei sehr starken Farben. **Linear** ist exakt, aber starke Farben können sprenkeln. **Dichte** sprenkelt nicht, starke Farben sind aber etwas matter.
*   **Kalibrieren**: erstellt ein Profil aus drei Aufnahmen der freien Lichtquelle (Rot, Grün, Blau), aus Dateien oder von einer angeschlossenen Kamera (siehe CAMERA_SCANNING.md).

**Farbvermischung** (Farbfilm): Filmfarbstoffe, deine Lichtquelle und dein Sensor mischen die Farben leicht. Eine Matrix trennt sie wieder. Führe nach einer Änderung die **Rollenanalyse** erneut aus.

*   **Matrix**: die Matrizen für diesen Filmtyp. Eine Matrix mit *(approx)* stammt aus einem Datenblatt. Eigene `.toml`-Dateien gehören in `<Documents>/NegPy/crosstalk/` (siehe CROSSTALK.md). Die Regler-Schaltfläche öffnet den Editor. **+** erstellt eine neue Matrix. NegPy enthält keine Dia-Matrix.
*   **Stärke**: wie stark die Matrix wirkt.
*   Die Farbfeld-Schaltfläche öffnet **Aus Testtafel messen** (Farbnegative): Sie misst eine Matrix aus einer Aufnahme eines ColorChecker 24, SpyderCheckr 24 oder DKC-Pro auf dem Film. Ziehe die vier Punkte auf die Eckfelder.

**Farbton-Trimmung** (Kamera mit schmalbandigem Licht): dreht alle Farben auf dem Farbkreis, für ein Licht, das Gelb orange oder Grün oliv färbt. Lass den Wert bei weißem Licht auf 0. Sie wirkt auch bei Dias, wo das Sensor-Farbvermischungsprofil nicht wirkt.

<!-- panel:nfr_roll src:9f65149b -->
### 10.9 Rollennotizen

Verknüpft die Rolle mit einer [NFR](https://github.com/MatthiasToberer/nfr-format)-Datei (Negative Film Roll) der Version 1, dem offenen Format, das Film-Protokoll-Apps wie Negativicer schreiben. Kamera, Objektiv, Film, Entwicklung, Belichtung, Datum und GPS-Position füllen dann die leeren Metadatenfelder jedes Bildes.

*   **Importieren…**: wählt die `.nfr`- oder `.nfr.json`-Datei oder eine ältere `.negativicer`-Datei. Lade zuerst die Scans der Rolle.
*   Die Zeile oben nennt die Datei und zählt die Scans, die ein Bild gefunden haben.
*   **Zuordnen nach**: wie ein Scan sein Bild findet. **Dateinummer** nimmt die Zahl am Ende des Dateinamens. **Reihenfolge** nimmt die Reihenfolge der Dateinamen. **Automatisch** versucht zuerst die Zahl, dann die Reihenfolge. Nimm **Reihenfolge**, wenn die Namen mit einem Bildzähler der Kamera enden.
*   **Erstes Bild**: das Bild des ersten Scans, für **Reihenfolge**. Stelle es ein, wenn die Rolle mit Bildern beginnt, die du nicht gescannt hast.
*   **Gemessene Verschlusszeiten**: fügt jeder Belichtung die gemessene Verschlusszeit der Kamera hinzu, wenn die Datei eine enthält.
*   **Notizen entfernen…**: löst die Verknüpfung und leert die Werte, die die Notizen eingetragen haben. Werte, die du eingegeben hast, bleiben.

<!-- panel:metadata_gear src:1940cf12 -->
### Film und Ausrüstung

*   **Kamera / Objektiv / Filmsorte**: wähle aus deiner eigenen Ausrüstung (Reiter **Meine Ausrüstung**). **Andere…** öffnet den vollständigen eingebauten Katalog.
*   **Filmformat**: die Filmgröße, zum Beispiel `35mm`, `120` oder `4×5`. Eine Filmsorte füllt es aus.

<!-- panel:metadata_capture src:f0ad09b0 -->
### Aufnahme

*   **Bild**: die Bildnummer. Dateinamen können sie nutzen (`{{ frame }}`). Ist sie leer, ergibt eine Datei mit einem Namen wie `Roll001_Frame012` das Bild 12.
*   **Nummerieren…**: nummeriert die gewählten Bilder oder die ganze Rolle in Filmreihenfolge. Lege Start, Schrittweite und Richtung fest. **Verworfene Bilder überspringen** lässt verworfene Bilder aus.
*   **Datum**: wann du das Bild aufgenommen hast, als `1998`, `1998-07`, `1998-07-14` oder `1998-07-14 16:30`.
*   **Ort**: die Pin-Schaltfläche öffnet eine Karte. Du kannst auch Koordinaten oder einen Kartenlink einfügen. Die Karte nutzt OpenStreetMap.
*   **Zeitzone**: auf welche Zone die Uhr bei der Aufnahme eingestellt war. Leer übernimmt die Zone des Orts, die das Feld anzeigt. Gib eine Zone wie `Europe/Berlin` ein, um eine andere zu wählen. Der Export schreibt den UTC-Versatz für das Aufnahmedatum, damit Foto-Apps das Bild neben Fotos vom Handy einordnen.
*   **Aufnahmezeiten zuweisen** (Uhr-Schaltfläche): gibt den gewählten Bildern oder der ganzen Rolle einen Tag, eine Zeit in Filmreihenfolge, eine Zeitzone und einen Ort. Die Zeiten können von Fotos kommen, die du am selben Tag mit dem Handy aufgenommen hast.
*   **Belichtung**: Verschlusszeit, Blende, ISO und Belichtungskorrektur, falls du sie kennst, zum Beispiel `1/125s f/2.8 ISO 400 -1/3ev`. Eine Korrektur steht in Blendenstufen vor `ev`, und Summen wie `1+2/3ev` werden addiert.

<!-- panel:assign_capture_times src:6ee5fcea -->
### Aufnahmezeiten zuweisen

Gibt jedem Bild Tag, Zeit, Zeitzone und Ort, damit Foto-Apps die Bilder neben deine Handyfotos sortieren.

*   **Gewählte Bilder** oder **Ganze Rolle**: die Bilder, die **Anwenden** schreibt. Die anderen erscheinen abgeblendet, zählen aber mit.
*   **Bilder und Fotos** oder **Vergleichen**: bearbeite die Bilder, oder vergleiche jedes Handyfoto groß mit den Bildern um es herum.
*   **Vorwärts** oder **Rückwärts**: wähle **Rückwärts**, wenn der Scanner den Film mit dem letzten Bild zuerst eingezogen hat.
*   **Fotos in S/W**: deine Handyfotos in Schwarzweiß, wie der Film.
*   **Filmstreifen**: die Bilder in Filmreihenfolge. Klicke auf ein Foto unter **Referenzfotos** und dann auf das **+** zwischen den zwei Bildern, zwischen denen du es aufgenommen hast, oder ziehe es dorthin. Ein Foto steht nur nach älteren und vor neueren Fotos. **Bildgröße** setzt die Höhe der Bilder.
*   Wähle ein Foto im Streifen, um es zu **Verschieben** oder **Aus Streifen entfernen**. Klicke auf eine Linie, um die Rolle dort zu teilen, wo du nicht fotografiert hast.
*   **Vergleichen**: das Foto groß zwischen zwei Bildern. Die Pfeiltasten, **Frühere Lücke** und **Spätere Lücke** verschieben es. **Hier einsetzen** oder `Enter` setzt es dort ein und zeigt das nächste Foto, oder nimmt ein eingesetztes Foto heraus. **Überspringen** lässt es weg.
*   `Leertaste` oder ein Doppelklick zeigt ein Bild groß; die Pfeiltasten gehen den Streifen entlang.
*   Klicke auf ein Bild, um es zu bearbeiten. Ein Wert, den du an einem Bild setzt, gilt auch für die nächsten Bilder im Abschnitt, bis zu einem Bild mit eigenem Wert. **×** entfernt ihn.
*   **Zeit**: eine Zeit nur für dieses Bild. **Tag** und **Zeitschritt** bestimmen die Zeit der Bilder ohne Foto in der Nähe.
*   **Ort** und **Zeitzone**: ein gewählter Wert hat Vorrang. Sonst behält ein Bild seinen Ort oder übernimmt Ort und Zone des nächsten Fotos.
*   **Fotos hinzufügen…**: fügt Handyfotos hinzu (HEIC oder JPEG), oder ziehe sie auf den Dialog. **Foto entfernen** nimmt das gewählte Foto heraus.
*   **Vorschau**: Zeit, Ort und Quelle jedes Bilds. **Mit Handyfotos** fügt deine Fotos in der Reihenfolge hinzu, die Foto-Apps verwenden.

Eine rote Meldung sperrt **Anwenden**: Setze den fehlenden Tag, oder prüfe die Fotos und die Richtung. Rückgängig nimmt ein **Anwenden** in einem Schritt zurück.

<!-- panel:metadata_process src:06f674a3 -->
### Entwicklung

Wie der Film entwickelt wurde.

*   **Gespeicherte Entwicklung**: ein Rezept aus Meine Ausrüstung, das die Felder darunter füllt. Wenn du in ein Feld tippst, wird es getrennt.
*   **Entwickler** und **Verdünnung**: zum Beispiel `D-76` und `1+1`.
*   **Push / Pull**: von `Push +3` bis `Pull -3`.
*   **Zeit** und **Temperatur**: die Zeit als `9:30` oder in Minuten, die Temperatur in °C.

<!-- panel:metadata_scanning src:071b09be -->
### Scannen

*   **Gespeicherter Aufbau**: ein Scan-Aufbau aus Meine Ausrüstung.
*   **Scannen**: wie du gescannt hast, oder Notizen.
*   **Rolle**: der Rollenname. Dateinamen können ihn nutzen (`{{ roll }}`). Ein Scan mit Kamera oder Filmscanner kann ihn ausfüllen. Ist er leer, ergibt eine Datei mit einem Namen wie `Roll001_Frame012` die Rolle `Roll001`. Hat der Dateiname eine andere Form, nutzt `{{ roll }}` den Namen der Rolle in der Bibliothek.

<!-- panel:metadata_preview src:298d661c -->
### Metadaten-Vorschau

Die Karte ganz oben fasst zusammen, was in die exportierte Datei kommt, und nennt, was nicht gesetzt ist.

*   **Alle Felder**: zeigt jedes Feld, das der Export schreibt.
*   **Auf Rolle anwenden**: gibt der ganzen Rolle die Werte dieses Bildes für Ausrüstung, Entwicklung und Scannen. Die Schaltfläche erscheint nur, solange sie von der Rolle abweichen. Datum, Ort und Belichtung bleiben beim Bild.
*   **Aus Ordnernamen ableiten** (Menü ⋮): füllt leere Felder (Kamera, Film, ISO, Datum) aus dem Ordnernamen.
*   **Beschreibung…** (Menü ⋮): wählt die Felder, aus denen die Bildbeschreibung besteht (zunächst Kamera, Objektiv, Film und ISO).
*   **Original-Metadaten schützen** (Menü ⋮): exportiert stattdessen die unveränderten Metadaten der Quelldatei.

Kamera, Objektiv und Film kommen in die Standard-EXIF-Felder, dein Scanner in die eigenen XMP-Felder von NegPy. Eine in der Kamera vergebene Sternebewertung wird übernommen.

<!-- panel:gear_items src:1c45c908 -->
### Meine Ausrüstung

Deine Ausrüstungsliste, die jede Ausrüstungsauswahl nutzt. **Kategorie** wählt **Kameras**, **Objektive**, **Filmsorten**, **Entwicklungen** (Entwicklungsrezepte) oder **Scan-Aufbauten**. Sie wird in `~/NegPy/gear/` gespeichert.

*   **+**: kopiert einen Eintrag aus dem eingebauten Katalog, oder **Eigenes hinzufügen**, um einen einzutippen.
*   **Katalog**: zeigt zusätzlich die eingebauten Modelle.
*   **Kopieren / Papierkorb**: dupliziert oder löscht den gewählten Eintrag. Eingebaute Einträge lassen sich nicht löschen.

<!-- panel:gear_presets src:17a221ff -->
### Vorgaben

Gespeicherte Metadatensätze, zum Beispiel eine Kamera mit Objektiv und Film. Sie werden in `~/NegPy/presets/metadata/` gespeichert.

*   **Auf dieses Bild anwenden**: schreibt die Felder der Vorgabe auf dieses Bild. Andere Felder bleiben.
*   **+**: speichert die Metadaten des aktuellen Bildes unter einem Namen.
*   **⋮** oder Rechtsklick auf eine Vorgabe: anwenden, duplizieren, bearbeiten oder löschen.
*   **Details**: bearbeite die Felder der Vorgabe. **Notizen** ist freier Text.

Eine Filmsorte legt das Format fest. Setze ein Format wie `6×7` daher nach der Filmsorte.

<!-- panel:export_presets src:b7511145 -->
### Vorgaben

Gespeicherte Export-Rezepte: Format, Größe, Farbe, Ordner und Dateiname. Schalte die gewünschten ein, dann schreibt **Vorgaben exportieren** jedes Bild einmal pro Vorgabe. **Verwalten** bearbeitet sie. Vorgaben funktionieren nicht mit linearer Ausgabe.

<!-- panel:export_alongside src:ef285087 -->
### Begleitexporte

Zusätzliche Dateien neben dem Abzug. Jede hat links einen Schalter und rechts eine einmalige Aktion.

*   **Abzugsnotizen**: eine beschriftete Kopie des Bildes mit Abwedeln, Nachbelichten und Abzugseinstellungen, wie sie ein Dunkelkammer-Printer führt. **Vorschau** zeigt sie (`Shift+N`). **Notizen exportieren** speichert sie.
*   **Auto-Dichte / Gradation**: **Beim Export festschreiben** fixiert die automatische Helligkeit und den Kontrast jedes exportierten Bildes, damit sie sich später nicht ändern. **In Rolle festschreiben** tut das jetzt für jedes sichtbare Bild.
*   **Bearbeitungs-Sidecar-Dateien**: **Beim Export speichern** schreibt neben jede Quelle eine `.negpy`-Datei mit der Bearbeitung. **Sidecar-Dateien exportieren** schreibt sie für alle sichtbaren Bilder. Rechtsklick auf ein Bild → **Bearbeitung aus Sidecar-Datei laden…** liest eine zurück.

<!-- panel:contact_sheet src:68b2cdfa -->
### Kontaktbogen

Im Menü am Pfeil der Schaltfläche **Export**. Ein Kontaktbogen zeigt die ganze Rolle als Filmstreifen auf einem Blatt Papier, wie ein Kontaktabzug in der Dunkelkammer.

*   **Kontaktbogen…**: öffnet den Bogen. Ziehe an einer Kante des Papiers, um die Größe zu ändern.
*   **Filmformat**: 35mm, 35mm Half Frame oder 120 (bei 120 mit **Bildgröße**).
*   **Papier**, **Breite**, **Höhe** und **DPI**: Größe und Auflösung des Bogens. Das Standardpapier fasst eine Rolle mit 36 Aufnahmen.
*   **Reihenfolge**: nach Dateiname, nach Datum, nach Rolle und Bildnummer oder nach Szene, mit einem neuen Streifen oder einer neuen Zeile für jede Szene.
*   **Abzug**: **Wie bearbeitet** oder **Reiner Probeabzug**: die ganze Rolle mit einer Belichtung und normalem Kontrast. So siehst du, welche Negative dünn oder dicht sind.
*   **Bilder wählen**: Klicke auf ein Bild, um es auszulassen oder wieder aufzunehmen. Verworfene Bilder sind zu Beginn ausgelassen.
*   **Randaufdruck**: die Markierungen des Filmherstellers am Rand, zum Beispiel Filmname, Bildnummern und die farbigen Linien, die ein Film neben seinen Perforationen druckt.
*   **Rollenbeschriftung**: Rollenname, Film, Kamera und Datum über den Streifen. Gib in **Beschriftungstext** deinen eigenen Text ein, um ihn stattdessen zu drucken.
*   **Weißes Papier**: druckt auf Weiß und spart so Tinte auf einem Heimdrucker.
*   **Filmränder**: Aus druckt die Bilder aufrecht, jedes in seiner eigenen Form, in Zeilen wie auf dem Leuchttisch. Der Bogen hat dann keine Perforation und keinen **Randaufdruck**.
*   **Ordner**: der Ordner für die Bögen. Leer verwendet den Exportordner.

Die Bögen werden als `contact_sheet.jpg` gespeichert (`contact_sheet_1of2.jpg` und folgende bei einer langen Rolle).

<!-- panel:soft_proof src:fee28ad5 -->
### Softproof

Der Tab **Proof** zeigt am Bildschirm, wie das Bild auf einem bestimmten Drucker und Papier aussieht. Er ändert nur die Vorschau, nie den Export. Papier zeigt keine so leuchtenden Farben wie ein Bildschirm, darum wirkt ein korrekter Proof matter.

*   **Proof am Bildschirm** (`Shift+P`): schaltet den Proof ein oder aus. Solange er an ist, zeigt die Bildinfo unter dem Foto **Softproof** und das Profil.
*   **Vorgabe**: ein gespeichertes Setup aus Drucker und Papier.
*   **Profil**: das Drucker- oder Papierprofil. Es folgt dem Exportprofil, bis du eines wählst. Ein Graustufenprofil macht die Vorschau grau, darum zeigt ein Farbbild dann unter dem Foto eine gelbe Warnung.
*   **Umsetzung**: **Relativ farbmetrisch** behält druckbare Farben genau und beschneidet den Rest. **Wahrnehmung** staucht alle Farben und passt zu sehr bunten Bildern. **Sättigung** ist für Diagramme und Grafiken.
*   **Schwarzpunktkompensation**: bildet den dunkelsten Ton auf das Schwarz des Papiers ab.
*   **Papierweiß simulieren** und **Tintenschwarz simulieren**: zeigen das echte Weiß und Schwarz des Papiers.
*   **Gamutwarnung**: zeigt Farben, die der Drucker nicht drucken kann, in Grau.
*   **Proof-Diagramme**: die Histogramme, Analysediagramme und die Zonen-Überlagerung zeigen den Abzug als Softproof. Beschneidung und Beschneidungs-Überlagerung zählen die Tonwerte am Schwarz und Weiß des Papiers.
*   **Anzeige**: das Profil deines Monitors, automatisch erkannt.

<!-- panel:scan_source src:dbdb5ef5 -->
### Scanner

*   **Scanner**: **Filmscanner** für einen eigenen Filmscanner (die Karten Gerät, Film & Qualität und Bildausschnitt), oder **Kamera** für eine Kamera auf einem Reprostativ (die Karten Kamera und Vorgabe).
*   **Scan**: startet den Scan und wird währenddessen zu **Stopp**. Der Text daneben oder darunter zeigt, was der Scan macht, und dann seinen Fortschritt. Bei einer Kamera nennt er auch, was noch fehlt.

<!-- panel:scan_device src:d184bd18 -->
### Gerät

*   **Backend**: **SANE** (Linux und macOS), **Nikon Coolscan (nkscan)** oder **pyOpticfilm (Plustek)**. Die Regler richten sich nach den Angaben des Scanners.
*   **Gerät**: der Scanner. Mit den Pfeilen aktualisierst du die Liste. Das Auswurfmenü hat **Jetzt auswerfen** und bei einem Streifen- oder Diaeinzug **Auswerfen, wenn fertig**. Das gibt den Streifen nach einem Stapel zurück oder jedes Dia nach seinem Scan.
*   **Kalibrieren** (Coolscan): misst das Licht des Scanners neu, wie Nikon Scan. Nutze es, wenn Scans nach langer Betriebszeit Streifen zeigen. Entnimm zuerst den Film. Es dauert etwa zwei Minuten.
*   **Debug-Protokoll** (Coolscan): schreibt `nkscan.log` in den NegPy-Ordner. Für einen Fehlerbericht wähle **Trace**, wiederhole das Problem und hänge die Datei an.
*   **Scan-Taste** (Plustek 8100 V2): startet einen Scan mit der Taste am Scanner. Eine gehaltene Taste wiederholt den Scan nicht.

NegPy hält macOS und Windows während des Scans wach. Schalte unter Linux vor einer langen Rolle den automatischen Ruhezustand aus.

**Plustek**: Der OpticFilm 8200i SE, 8200i, 8100 V2, 8300i SE, 135i, 7600i v1 und 7600i v2 funktionieren. Probiere bei anderen Modellen SANE. Der 135i scannt die Bilder in seinem Halter. Zieh den Halter nach dem Auswerfen heraus und setz ihn vor dem nächsten Scan neu ein. Richte unter Windows zuerst den USB-Treiber ein ([PLUSTEK_WINDOWS.md](PLUSTEK_WINDOWS.md)). **Coolscan**: braucht kein SANE. Unter Linux braucht USB eine udev-Regel für den Hersteller `04b0`.

<!-- panel:scan_quality src:19166f73 -->
### Film & Qualität

*   **Film**: Farbnegativ, S/W-Negativ, Dia oder Kodachrome. Er bestimmt die Bilderkennung, die Messung, ob Infrarot angeboten wird und den Filmmodus jedes neuen Bildes.
*   **Filmformat**: die Bildlänge (35mm, 6×6, 6×4.5 und andere). Es setzt auch das Zuschnittverhältnis jedes neuen Bildes. Ausgeblendet, wenn der Halter sie festlegt.
*   **Auflösung** und **Bittiefe**: dpi und Bits pro Kanal des Scans.
*   **Scanmodus** (Plustek): **Mehrfachdurchgang** mittelt mehrere Scans für weniger Rauschen. **Adaptive Mehrfachbelichtung** verbindet eine kurze und eine lange Belichtung für mehr Umfang, die lange wird für jedes Bild bestimmt. **Feste Mehrfachbelichtung** nutzt wie SilverFast bei jedem Bild die eine lange Belichtung des Scanners (8200i SE, 8100 V2 und 8300i SE). Der 7600i v2 und der 8200i bieten Adaptive Mehrfachbelichtung, aber keinen Mehrfachdurchgang.
*   **Samples** (Coolscan, Dimage Scan Dual IV): liest jede Zeile mehrfach, für weniger Rauschen in den Schatten. Langsamer.
*   **Qualitätsprofil** (Plustek 8100 V2): ein Profil für Tempo, weniger Rauschen oder mehr Details in dichtem Film wählen. Jedes Profil setzt Scanmodus, Durchgänge, Samples und Auto-Belichtung. Eine Änderung an einem Regler erzeugt ein benutzerdefiniertes Profil.
*   **Infrarot**: **IR** scannt einen Infrarotkanal für die Staubentfernung auf der Karte Retusche. **ICE** (Coolscan) entfernt den Staub stattdessen im Scanner. Ein Scanner ohne ICE zeigt nur einen **IR**-Schalter. Nicht für S/W. Bei Kodachrome sind beide zunächst aus, weil ICE dort feine Details löschen kann.
*   **Superfine** (Coolscan): scannt eine Zeile pro Durchgang. Langsamer.
*   **Grain Dissolver** (DiMAGE Scan Elite 5400): bewegt den Diffusor des Scanners in den Lichtweg, für weicheres Korn und gleichmäßigeres Licht. Langsamer. Vorschauen scannen ohne ihn.
*   **Autofokus**, **Auto-Belichtung** und **Belichtung**: Fokus und Belichtung am Scanner, vor dem Scan.
*   **Erweitert** (Coolscan): öffnet die folgenden Einstellungen.
*   **Analoge Verstärkung** (Coolscan): mehr oder weniger Scanner-Belichtung als die gemessene, in Blenden. Der Pfeil öffnet **Rot**, **Grün** und **Blau**, einen Regler pro Kanal.
*   **Weißabgleich sperren** (Coolscan): behält bei der Messung die eigene Farbbalance des Scanners. Aus misst jeden Kanal einzeln, für den größten Umfang. Es ist bei Dias an und bei Negativen aus.
*   **Streifen entfernen** (Coolscan): entfernt die feinen Streifen, die die Sensorzeilen beim gemeinsamen Scannen hinterlassen können. Erscheint nur, wo der Scan welche haben kann, also nicht mit **Superfine**.

<!-- panel:scan_framing src:945dad86 -->
### Bildausschnitt

*   **Bilder**: `1-6`, `1,2,5` oder leer für alle. Die Streifenvorschau füllt das Feld aus.
*   **Streifenvorschau…** (Streifeneinzug): zeigt alle Bilder, um sie zu platzieren und zu wählen. **Vorschau…** (manueller Halter): legt ein Zuschnittsfenster fest. **Leeren** setzt es zurück. **Bilder erkennen** findet die Bilder nach einer Bewegung des Films erneut.
*   **Bild messen…** (Coolscan): misst die Belichtung an einem Bild und nutzt sie für jeden späteren Scan, damit alle Bilder einer Rolle zusammenpassen. **Entsperren** beendet das. Miss für jede Rolle neu.
*   **Prescan…** (Plustek): eine schnelle Vorschau des ganzen Bereichs. Ziehe einen Zuschnitt auf, dann liest der nächste Scan nur diesen Bereich.

<!-- panel:scan_camera src:0145e5d1 -->
### Kamera

Scannt mit einer Kamera auf einem Reprostativ, per USB im Modus **PC Remote** verbunden (macOS und Linux; sie braucht `python-gphoto2`). Mit einem NegPy-**Scanlight** steuert NegPy auch das Licht. CAMERA_SCANNING.md beschreibt die Einrichtung.

*   **Kamera** / **Licht**: der Verbindungsstatus. Das Licht wird bernsteinfarben, wenn es warm läuft. Unter Linux muss dein Benutzer für das Scanlight in der Gruppe `dialout` sein.
*   **Live-Ansicht**: ein Livebild der Kamera. Klicke, um die Fokuslupe zu setzen, und fokussiere, bis die **Fokusanzeige** **am Maximum** zeigt. Stelle ISO, Verschlusszeit und Blende hier oder an der Kamera ein. Beim Schließen kehrt das Scanlight in den vorherigen Zustand zurück.
*   **Histogramm** und **Zebras**: das Histogramm des Bildes und Streifen auf Bereichen kurz vor der Beschneidung, in den Beschneidungsfarben, die Farbsehen festlegt.
*   **Messen**: stellt die Verschlusszeit so ein, dass der hellste Bereich, der nicht beschnitten werden darf (der klare Film eines Negativs, die Lichter eines Dias), knapp unter der Beschneidung liegt. Miss vor dem ersten Scan. Ohne kalibrierte Vorgabe nutzt ein Scan die Belichtung, die an der Kamera eingestellt ist, und NegPy fragt nach, bevor es ungemessen scannt.
*   **Scan** nimmt das nächste Bild auf und importiert es. **Neu aufnehmen** (der Wiederholungspfeil) nimmt das letzte Bild erneut auf. Wenn ein Scan beschneidet, zeigt die Statuszeile, wie viel vom Bild beschnitten wurde. Im Fenster der Live-Ansicht scannt `Space` oder `S` und `R` nimmt neu auf. Mit einem Scanlight wählen **R**, **G**, **B** und **IR**, welche Belichtungen Neu aufnehmen wiederholt.
*   **Aufnahmeverzögerung**: wartet vor der ersten Belichtung, damit sich ein wackliger Tisch beruhigt.
*   **Licht eingeschaltet lassen** (die Glühbirne): hält das Scanlight nach jedem Scan an, damit du das nächste Bild einrichten kannst.
*   **Film** (mit einem Lento Dock): was das Dock beim Klick auf Scan tut. **Nächstes Bild** transportiert den Film nach jedem Scan um ein Bild. **Ganzer Streifen** scannt jedes Bild und wirft den Streifen dann aus; Stopp beendet den Lauf. Neu aufnehmen bewegt den Film nie. **Auswerfen** transportiert den Streifen heraus. Die Taste S des Docks wirkt wie Scan.
*   **Flat Field aufnehmen**: nimmt nach dem Auswerfen eines ganzen Streifens das leere Dock auf und speichert es als Flat-Field-Profil der Rolle.

<!-- panel:scan_light src:3499cd53 -->
### Vorgabe

Sichtbar, solange ein Scanlight verbunden ist. Eine Vorgabe enthält die Lichtwerte und die Kamerabelichtung für eine Filmart.

*   **Vorgabe**: Licht und Belichtung für jeden Scan. Mit **+** fügst du eine auf drei Arten hinzu:
    *   **Integrierte Vorgaben**: sofort nutzbar, ohne Kalibrierung: **Weißlicht**, **Weißlicht + IR**, **Trichrom** und **Trichrom + IR**. Sie nutzen die Belichtung der Kamera, die der Belichtungsmesser einstellt. Weißlicht braucht ein Scanlight mit weißer LED (v4, Big Scanlight).
    *   **Auf der Filmbasis kalibrieren…**: Setze das Rechteck auf klaren Film und starte die Kalibrierung. NegPy ermittelt die Lichtwerte und die Verschlusszeit.
    *   **Von Hand einstellen**: Stelle die Regler selbst ein und speichere sie als Vorgabe. Ohne verbundene Kamera speichert sie keine Belichtung, und ein Scan nutzt die eigene der Kamera.
*   **Rot**, **Grün**, **Blau**, **Weiß**: die Lichtwerte (0 bis 255). **Licht an** schaltet das Licht ein, um den Film einzurichten, oder aus.
*   **Aufnahmemodus**: **Trichrom** macht eine Belichtung pro Farbe und fügt sie zusammen. **Einzelbelichtung** macht eine Belichtung mit allen drei Farben an. **Mischen** hält die Kamera in Bulb offen und schaltet Rot, Grün und Blau nacheinander ein, für eine Datei. Ein Trichrom- oder Misch-Preset kann zwischen beiden wechseln.
*   **Auslösung** (Mischen): was den Verschluss offen hält. **USB** nutzt die Bulb-Steuerung der Kamera. **Kabel** nutzt ein Fernauslöserkabel in der 3,5-mm-Buchse des Scanlight, für Belichtungen bis 2,55 s.
*   **Sensorprofil** (Misch-Vorgabe ohne eigenes Profil): das Sensor-Farbvermischungsprofil für ihre Scans. Scannen wartet auf eines. Die Schaltfläche mit den Röhrchen erstellt eines.
*   **Sensor-Farbvermischungsprofil erstellen** (Einzelbelichtung oder Mischen): speichert zusätzlich ein Sensor-Farbvermischungsprofil, das die Scans dieser Vorgabe nutzen (siehe Kalibrierung, §10.8).
*   **ISO**, **Verschlusszeit**, **Blende**: die Belichtung der Vorgabe. Eine Änderung gilt, bis du die Vorgabe erneut wählst. Die Messtaste misst.
*   **IR-Verschlusszeit** und **Infrarot** (Lichter mit Infrarot-LEDs): fügt jedem Scan eine Infrarotbelichtung für die IR-Entfernung hinzu, gespeichert als `_IR`-Datei, die der Filmstreifen ausblendet. Es braucht eine Kamera, die Infrarot sieht (Vollspektrum oder umgebaut), und manuellen Fokus. Nur für Farbfilm.
*   **Kanalverzögerung**: eine Pause zwischen den Belichtungen eines Scans oder einer Kalibrierung, auch vor der Infrarotbelichtung, für Kameras, die sie brauchen.

<!-- panel:scan_output src:70f23d78 -->
### Ausgabe

Gilt für beide Scanner.

*   **Ordner**: wo die Scans gespeichert werden.
*   **Scans sind**: **Einzelne Fotos** landen im Ordner und erben keine Rolleneinstellungen, etwa für eine Schachtel gemischter Dias. **Eine Rolle** öffnet die Scans als Rolle, deren Bilder Einstellungen teilen können.
*   **Rolle** (Eine Rolle): der Name der Rolle und ihr Unterordner. Leer lassen, damit der Ordner selbst die Rolle ist. **+** springt zum nächsten unbenutzten Namen (`Roll001` zu `Roll002`).
*   Die Zeile darunter zeigt, wohin der nächste Scan geht. Sie warnt, wenn einzelne Fotos in einem Ordner landen würden, der schon eine Rolle ist.
*   **Neue Rolle…**: richtet die nächste Rolle in einem Fenster ein. Die Zeile darunter zeigt, womit die nächste oder die gerade gescannte Rolle beginnt. Der Stift ändert es. **×** verwirft es vor dem ersten Scan.
*   **Format** und **Dateiname** (Filmscanner): TIFF oder TIFF (mono) für S/W, und das Muster für den Dateinamen (`{{ date }}`, `{{ seq }}`).

<!-- panel:scan_strip src:582c41f0 -->
### Streifenvorschau

Zeigt den ganzen Streifen, um die Bilder vor dem Scan zu platzieren und zu wählen. Klicke auf ein Bild, um es rechts groß zu öffnen.

*   **Alle**, **Keine** und die Nummer unter jedem Bild wählen die Bilder für den Scan. Ein ausgeschaltetes Bild ist dunkel.
*   **Zuschnitt**: Ziehe auf dem großen Bild. **Zuschnitt löschen** entfernt den Zuschnitt dieses Bildes, **Zuschnitte löschen** entfernt alle.
*   **Versatz** (Bild): verschiebt nur dieses Bild. Klicke auf den Wert, um einen einzugeben. Der weiße Rahmen zeigt das Bild, das NegPy gefunden hat.
*   **Bildvorschau** (Auge, Streifeneinzug): scannt die Vorschau dieses Bildes erneut.
*   **Versatz** (Ganzer Streifen): verschiebt jedes Bild entlang des Films, damit es zu den Bildern passt. Eine gelbe Zeile meldet, wenn er in ein Bild schneidet.
*   **Drift**: ein Versatz, der von Bild zu Bild wächst.
*   **Alle in der Vorschau** (Streifeneinzug) oder **Bilder erkennen** scannt die Vorschauen. **Vorschau stoppen** oder `Esc` beendet das vorzeitig und behält die gefundenen Bilder.
*   **Größe** legt die Kachelgröße fest.
*   **Tasten**: Im Streifen wechseln die Pfeiltasten das Bild, und die `Leertaste` schaltet es ein oder aus. Im großen Bild verschieben die Pfeiltasten den Zuschnitt, mit `Umschalt` ändern sie seine Größe, und `Entf` entfernt ihn.
*   **Bildausschnitt anwenden** behält den Bildausschnitt, und **Scan** startet auch den Scan. **Abbrechen** fragt, bevor deine Änderungen verloren gehen.
