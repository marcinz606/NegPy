# NegPy-Benutzerhandbuch: Bereiche mit den Reglernamen „Digital“

Ein Bereich, der hier fehlt, lautet mit beiden Namenssätzen gleich und kommt aus USER_GUIDE.de.md. Jede Markierung enthält den Hash ihres Bereichs in USER_GUIDE.digital.en.md.

<!-- panel:analysis src:f255f05d -->
### 3. Analyse-Anzeige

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

Klicke auf eine Zone im Streifen, dann auf eine Stelle im Bild, und diese Stelle wird in dieser Zone abgezogen. Ein Pin setzt die Belichtung, ein zweiter auch den Kontrast. **Zonen platzieren** (oder Enter) übernimmt das Ergebnis, `Esc` bricht ab.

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

<!-- panel:basic src:7d12a5a6 -->
### Einfach: die Regler, die die meisten Bilder brauchen

Der erste Tab unter **Bild**. Jeder Regler hier ist derselbe wie auf seiner eigenen Karte, eine Änderung erscheint also an beiden Stellen.

*   **Auto**: NegPy stellt Helligkeit und Kontrast für jedes Bild ein (Auto-Belichtung und Auto-Kontrast zusammen).
*   **WB wählen**: Klicke im Bild auf etwas, das grau sein soll. NegPy korrigiert die Farbe.
*   **Probestreifen**: legt hellere, dunklere, kontrastärmere und kontrastreichere Versionen rund um dein Foto. Klicke auf die Version, die dir gefällt.
*   **Auto-Zuschnitt**: findet die Kanten des Bildes und schneidet darauf zu.
*   **Belichtung**: wie hell oder dunkel der Abzug ist. Höher ist heller.
*   **Kontrast**: Höher gibt mehr Kontrast.
*   **Temperatur**: macht das Bild wärmer oder kühler.
*   **Abzugssättigung**: Farbstärke im Abzug. 1 ist unverändert.
*   **Schärfen**: macht Details schärfer.
*   **Papier**: das Papier, auf das das Bild abgezogen wird.

Wenn sich dieser Tab öffnet, gehen die Karten Farbe, Ton und Papieransprache zurück auf **Global**. So ändern diese Regler das ganze Bild.

<!-- panel:tone src:8be3ea0e -->
### 5.1 Tonwerte: Helligkeit und Kontrast

Wie hell oder dunkel der Abzug ist und wie viel Kontrast er hat.

*   **Belichtung** (Dunkelkammer: Abzugsdichte): wie hell oder dunkel der Abzug ist. Höher ist heller.
*   **Kontrast** (Dunkelkammer: ISO-R-Gradation): Höher gibt mehr Kontrast. Etwa 0 ist normal.
*   **Auto** (der Zauberstab, auch in der Leiste des Tabs Belichtung): **Auto-Belichtung** und **Auto-Kontrast** stellen Helligkeit und Kontrast für jedes Bild ein, damit eine Rolle gleichmäßig abgezogen wird. Ein Regler zeigt dann den automatischen Wert: Bewege ihn zum Anpassen, doppelklicke darauf für den Rückweg. Ein Rechtsklick auf den Zauberstab schaltet beide ein oder aus. Das Auto-Menü enthält außerdem:
    *   **Zielwerte festlegen…**: die Helligkeit und den Kontrast, die Auto anstrebt.
    *   **Auto-Belichtung/-Kontrast einrechnen**: behält die automatischen Werte dieses Bildes und schaltet Auto dafür aus.
    *   **Schwarz halten**: Wenn du die Schatten aufhellst, bleiben die tiefsten Schwarztöne schwarz.
*   **Probestreifen** (`Shift+T`): Versionen rund um dein Foto, nach unten dunkler und nach rechts kontrastreicher. Klicke auf eine, um dorthin zu gehen, und drücke dann **Behalten**.
*   **Schatten** / **Lichter** (Dunkelkammer: Schattendichte und Dichte der Lichter; Falte unter Belichtung): hellen nur die Schatten oder nur die Lichter auf oder dunkeln sie ab. Höher ist heller.
*   **Schattenkontrast** / **Lichterkontrast** (Dunkelkammer: Schattengradation und Gradation der Lichter; Falte unter Kontrast): Kontrast nur in den Schatten oder nur in den Lichtern.
*   **Weißpunkt** / **Schwarzpunkt**: wie früh die hellen Bereiche Weiß und die dunklen Bereiche Schwarz erreichen. Höher macht dieses Ende heller, niedriger macht es dunkler.
*   **Effekte** (Dunkelkammer: Druckhilfen; Falte):
    *   **Lichterdetails** (Dunkelkammer: Vorbelichtung): bringt Details in den hellsten Bereichen zurück. Das ganze Bild wird dabei etwas dunkler. Erhöhe danach die Belichtung.
    *   **Diffusion**: ein weiches Glühen. Dunkle Bereiche breiten sich in helle aus.
    *   **Lokales Tonemapping** (Dunkelkammer: Kontrastmaske): öffnet große dunkle Bereiche, hält große helle zurück und erhält feine Details. Fujifilm-Frontier-Scanner erreichen mit HyperTone einen ähnlichen Effekt. Bereiche weit vom mittleren Grau ändern sich am meisten, daher ändert sich ein kontrastarmes Bild wenig.
*   **Global / R / G / B**: R, G oder B wendet die Kontraste und die Punkte nur auf eine Farbe an, für einen Farbstich, der in Schatten und Lichtern unterschiedlich ist.

<!-- panel:color src:b7ce8418 -->
### 5.2 Farbe: Weißabgleich und Farbstiche

Diese Karte (Dunkelkammer: Filterung) korrigiert die Farbe des Abzugs, wie die Farbfilter eines Vergrößerers in der Dunkelkammer. **Global / Schatten / Lichter** wendet die Farbregler auf das ganze Bild an oder vor allem auf seine dunklen oder hellen Teile.

*   **ML-AWB** (Farbnegativ): automatischer Weißabgleich. Ein heruntergeladenes Modell liest die Farbe des Lichts und korrigiert sie, zum Beispiel unter dunstigem Himmel. **Stärke** legt fest, wie weit. Die anderen Regler wirken zusätzlich. Um ML-AWB für mehrere Fotos umzuschalten, klicke sie im Filmstreifen mit der rechten Maustaste an. Beim Einschalten gehen **Temperatur** und die anderen Farben auf neutral, wie bei den Befehlen **ML-AWB für das Bild** und **ML-AWB für die Rolle**. Diese führen es jedes Mal neu aus.
*   **WB wählen**: Klicke im Bild auf etwas, das grau sein soll. NegPy korrigiert die Farbe so, dass es grau wird.
*   **Temperatur**: macht das Bild wärmer oder kühler.
*   **Rot/Cyan**, **Grün/Magenta**, **Blau/Gelb** (Dunkelkammer: Cyan, Magenta, Gelb): verschieben die Farbe in die eine oder die andere Richtung.
*   **Ring-around** (`Shift+F`): legt sechs leicht unterschiedliche Farben rund um dein Foto. Klicke auf die Version, die richtig aussieht, und drücke dann **Behalten**. Es kann das ganze Foto ändern oder vor allem Schatten oder Lichter.
*   **Farbstichentfernung**: entfernt einen Farbstich, der in den dunklen und hellen Teilen des Bildes unterschiedlich ist. Der Start liegt bei 0,5 (halb) bei Farbnegativen und bei 0 bei Dias. Blätter, Himmel und Wasser gelten nicht als grau und behalten ihre Farbe.
*   **Filter**: ein Farbfilter, wie er bei Schwarzweißfilm vor dem Kameraobjektiv sitzt. Er erscheint nur bei einem Farbnegativ oder Farbdia in S/W, und ersetzt die Regler darüber. Jeder Filter dunkelt die Farben ab, die seiner eigenen gegenüberliegen. Gelb #8, Tiefgelb #15, Orange #21 und Rot #25 machen einen blauen Himmel Schritt für Schritt dunkler. Rot macht außerdem Blätter dunkel und Haut blass. Gelbgrün #11 und Grün #58 machen Blätter heller und Haut dunkler. Keiner gibt den Look eines normalen Schwarzweißfilms.

<!-- panel:paper src:8d3a398d -->
### 5.3 Papierverhalten: das Papier

Das Papier, auf das das Bild abgezogen wird, und wie es Licht in Tonwerte von Schwarz bis Weiß umsetzt.

*   **Papier**: das Abzugspapier. Ein echtes Papier legt Kontrastkurve und Farben nach den Daten seines Herstellers fest. **Digital (Adobe RGB)**, der Standard, ist ein ideales Papier. **Digital (Pakon)** hat die Farben eines Pakon-Laborscanners. **Digital (Frontier)** hat die Farben und die Kontrastkurve eines Fujifilm-Frontier-Laborscans. **Digital (Nikon Scan)** hat die von Nikon Scan, der Software der Nikon-Coolscan-Filmscanner.
*   **Papier-Probestreifen** (die gestreifte Schaltfläche): zieht dein Foto auf jedem Papier ab, in den Gruppen der Liste „Papier“. Klicke auf ein Papier, um es zu verwenden, und drücke dann **Behalten**. Ein Doppelklick macht beides.
*   **Abzugssättigung** (Dunkelkammer: Farbstofftrennung): Farbstärke im Abzug. 1 ist unverändert. **Farbschutz** (Dunkelkammer: Trennungsdämpfung) legt mehr von der Änderung auf matte Farben und weniger auf kräftige. **Sättigung** im Tab Look ändert stattdessen alle Farben gleichmäßig.
*   **Papierweiß**: zeigt das Weiß von echtem Papier, etwas dunkler als reines Weiß.
*   **Papierschwarz**: zeigt das Schwarz von echtem Papier, etwas heller als reines Schwarz.
*   **Kurvenform** (Falte):
    *   **Mitteltonkontrast** (Dunkelkammer: Snap): Kontrast in den Mitteltönen. Schwarz und Weiß bewegen sich nicht.
    *   **Weiche Schatten** (Dunkelkammer: Fuß): formt, wie die Schatten ins Schwarz übergehen. Positiv macht den Übergang weicher und öffnet die Schatten, negativ macht ihn härter. Schwarz bleibt, wo es ist.
    *   **Weiche Lichter** (Dunkelkammer: Schulter): formt, wie die Lichter ins Weiß übergehen. Positiv macht den Übergang weicher, negativ macht ihn härter, wobei Details verloren gehen können. Weiß bleibt, wo es ist.
*   **Global / R / G / B**: R, G oder B wendet die Kurvenregler auf eine Farbschicht an.

<!-- panel:local src:510facee -->
### 5.4 Abwedeln & Nachbelichten: Bereiche aufhellen oder abdunkeln

Zeichne eine Form. Nur dieser Bereich wird dann heller (Abwedeln) oder dunkler (Nachbelichten). Ein Dia nutzt diese Karte nicht, aber seine Masken bleiben erhalten.

*   **Zeichnen**: Klicke, um Punkte zu setzen. Schließe die Form mit Doppelklick, `Enter` oder einem Klick nahe am Startpunkt. Ziehe einen Punkt, um ihn zu verschieben. Klicke auf ein "+" an einer Kante, um einen Punkt hinzuzufügen. Klicke mit der rechten Maustaste auf einen Punkt, um ihn zu löschen.
*   **Oval**: Ziehe ein Oval auf. Mit seinen Griffen verschiebst, streckst und drehst du es.
*   **Abdeckkarte**: eine Nachbelichtung, die ausläuft, wie eine Karte, die über das Papier bewegt wird. Ziehe von der Kante mit voller Stärke (durchgezogene Linie) bis dorthin, wo sie endet (gestrichelte Linie).
*   **Maskenliste**: Klicke auf eine Maske, um sie auszuwählen. Mit den Symbolen schaltest du sie ein oder aus, kehrst sie um (wirkt überall außer innerhalb), zeigst ihren Umriss oder löschst sie. Die Regler für die ausgewählte Maske erscheinen unter der Liste.
*   **Nachbelichten**: Positiv dunkelt den Bereich ab, negativ hellt ihn auf. Die Einheit sind Blenden: +1 verdoppelt das Licht.
*   **Kantenweichheit**: wie weich die Kante ist.
*   **Kontrast** (Dunkelkammer: Gradation): Kontrast innerhalb der Maske. Positiv gibt mehr Kontrast.
*   **Lichterdetails** (Dunkelkammer: Vorbelichtung): holt Details in hellen Bereichen innerhalb der Maske zurück.
*   **Farbe** (Dunkelkammer: Filterung; Falte): **Rot/Cyan**, **Grün/Magenta** und **Blau/Gelb** ändern die Farbe nur innerhalb der Maske, zusätzlich zur Karte Farbe. Ein höherer Wert bei Blau/Gelb macht einen blauen Schatten wärmer. Schwarzweiß verwendet sie nicht.
*   **Tonwertgrenze**: **Lichter** oder **Schatten** lässt die Maske nur auf Töne wirken, die heller oder dunkler sind als der **Tonwertbereich** (0 ist Schwarz, V mittleres Grau, X Weiß). Eine Himmelsnachbelichtung endet dann an der Horizontlinie. **Tonwertübergang** legt fest, wie allmählich sie einsetzt.

**Abzugsnotizen** (`Shift+N`) markieren die Masken mit ihren Nummern und Werten im Bild, wie Notizen eines Druckers im Labor.

<!-- panel:lab src:4714795f -->
### 6.1 Lab: Farbe und Detail

Die Anpassungen, die ein Lab-Scanner nach dem Abzug vornimmt.

*   **Sättigung** (Dunkelkammer: Chroma): Farbstärke. 1 ist unverändert, 0 ist Schwarzweiß.
*   **Hautschutz**: verhindert, dass Hauttöne zu farbstark werden.
*   **Chroma-Entrauschen**: entfernt farbige Punkte. Das Filmkorn bleibt. Bei Farbfilm ist es auf 2,5 eingeschaltet.
*   **Schärfen**: schärft Details ohne farbige Kanten. Die Falte enthält **Methode** (Unsharp Mask macht Kanten klarer, Dekonvolution macht die Unschärfe des Scanners rückgängig), **Radius** (die Größe des Details in exportierten Pixeln; beurteile ihn in der **Exportgröße** oder mit der **Kornschärfe-Lupe**) und **Maskierung** (schärft nur Kanten, damit Himmel und Haut glatt bleiben).
*   **Auto-Maskierung** (der Zauberstab neben Methode, auch in der Kopfzeile des Tabs): stellt die Maskierung aus dem Korn jedes Bildes ein. Die Maskierung zeigt den verwendeten Wert, und ein Ziehen verschiebt ihn von dort nach oben oder unten. Ein Export misst das Korn in seiner eigenen Größe neu.
*   **Klarheit** (Dunkelkammer: CLAHE): lokaler Kontrast, um Details hervorzuheben. Hohe Werte können unnatürlich wirken.
*   **Kornreduzierung**: glättet das Filmkorn und erhält Kanten. Sie misst das Korn jedes Scans, daher passt ein Wert zu jedem Film und Scanner. Bei 100 % Zoom ist die Wirkung zu sehen. Ohne GPU-Beschleunigung verwenden Sie **Exportgröße** oder die **Kornschärfe-Lupe**. Bei 0 ist sie aus.
*   **Glühen** (Falte Effekte): ein weiches Glühen um helle Bereiche, wie der Weichzeichner eines Minilab-Scanners.
*   **Lichthof** (Falte Effekte): ein rotes Glühen um helle Bereiche, wie es manche Filme zeigen.

<!-- panel:finish src:b484cc10 -->
### 7.2 Finish: Vignette, Bildbühne, Rand

Wie der Abzug präsentiert wird. Die übrigen Regler jedes Effekts erscheinen, sobald sein erster Regler nicht 0 ist.

*   **Vignette**: **Stärke** (Dunkelkammer: Nachbelichten) hellt die Ränder auf (positiv) oder dunkelt sie ab (negativ). **Größe** legt fest, wie weit sie reicht. **Rundung** reicht von rund (0) bis zur Form des Abzugs (1).
*   **Ausgefeilte Bildbühne**: **Breite** zeichnet einen rauen schwarzen Rahmen um das Bild, wie eine im Labor breiter gefeilte Negativbühne. **Rauheit**, **Streulicht** (ein graues Glühen außerhalb des Rahmens) und **Ecken** formen ihn.
*   **Rand**: **Breite** legt ein Passepartout um den Abzug. **Unteres Gewicht** macht den unteren Rand breiter, wie bei einem Bilderrahmen. **Farbe**: **Papierweiß** passt zum Papier, **Benutzerdefiniert** nutzt eine Farbe, die du wählst.

<!-- panel:film src:9c1cc508 -->
### 10.1 Einrichtung

Was der Film ist und wie du ihn gescannt hast. Diese Angaben bestimmen, welche Karten und Regler erscheinen.

*   **Farbe / S/W / Dia**: Farbnegativ (C-41), ein Schwarzweißabzug oder Dia (E-6 und ähnlich). S/W druckt jedes Negativ in Schwarzweiß. Bei einem Farbnegativ bietet die Karte Farbe dann einen Kontrast-Filter.
*   **Positiv** (nur Dia): für eine Datei, die schon ein Positiv ist, etwa ein gescannter Abzug oder der Export einer anderen App. NegPy überspringt dann Inversion und Messung. Ein Dia, das keine Kamera-RAW ist, etwa ein TIFF, JPEG, JXL, ein Scanner-DNG oder ein Pakon-, Noritsu-, Coolscan- oder Flextight-Scan, startet als Positiv. Eine HDR-Zusammenführung oder ein Stitch solcher Dateien startet auch als Positiv. Für einen verblassten Scan nutze die Karte Ausbleichrestaurierung.
*   **S/W-Dia** (nur Dia): zeigt das Dia in Schwarzweiß, für S/W-Umkehrfilm wie Scala. Ein Farbdia bekommt dann den Filter.
*   **Kodierung** (Positiv, TIFF): wie die Werte das Licht kodieren. **Auto** liest das ICC-Profil der Datei, sonst gilt linear über 8 Bit und sRGB bei 8 Bit. **Linear** ist die lineare Ausgabe eines Scanners, etwa Nikon Scan mit ausgeschaltetem Farbmanagement. **2.2** ist ein Gamma von 2,2 in Adobe-RGB-Primärfarben.
*   **Gescannt mit** (Klappbereich): womit du dieses Bild gescannt hast.
*   **Kamera / Filmscanner**: womit dieses Bild gescannt wurde, aus der Datei gelesen, bis du eine Wahl triffst. Eine Wahl legt auch den Scanner im Scan-Reiter fest. Ist kein Bild geöffnet, richtet sie den nächsten Scan ein.
*   **Weißlicht / Schmalbandlicht** (nicht für ein S/W-Negativ): das Licht hinter dem Negativ, etwa ein Leuchtkasten (weiß) oder ein Scanlight (schmalbandig). Eine Wahl ist auch das Licht für neue Dateien.
*   **Weißabgleich** (Kamera): **Kamera-WB** nutzt den Weißabgleich der Kamera. **Linear-RAW** dekodiert neutral, für schmalbandiges Licht. Kamera und Licht stellen ihn ein.
*   **Für ganze Rolle nutzen**: gibt jedem Bild der Rolle die Angaben dieses Bildes.
*   **Rolle aufrichten**: dreht jedes Bild aufrecht (§4.2).
*   **ML-AWB für die Rolle** (Farbnegativ): schaltet ML-AWB für jedes Farbnegativ ein (§5.2).

Jedes Bild behält seine eigenen Angaben, sodass eine Rolle Bilder von Kamera und Filmscanner mischen kann. Eine Wahl ändert die ausgewählten Bilder und behält ein Papier, das du gewählt hast.

Eine Kamera zeigt Raw-Dekodierung und Optik. Mit Schmalbandlicht zeigt sie auch Trichrom und Kalibrierung.

<!-- panel:process src:e44b2bfe -->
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

Ein **Dia** braucht keine Umkehrung: Die Tonwertregler formen das Bild direkt. Auto-Belichtung und Auto-Kontrast sind aus. Schalte sie für ein verblasstes Dia ein. Auf einem Dia legt Bereich zeichnen die Fläche fest, die Schätzen, Schleier entfernen, Farbstichentfernung, Auto-Belichtung und Auto-Kontrast messen. Zeichne ihn, bevor du auf Schätzen klickst.

<!-- panel:export_alongside src:8a9ae6c4 -->
### Begleitexporte

Zusätzliche Dateien neben dem Abzug. Jede hat links einen Schalter und rechts eine einmalige Aktion.

*   **Abzugsnotizen**: eine beschriftete Kopie des Bildes mit Abwedeln, Nachbelichten und Abzugseinstellungen, wie sie ein Dunkelkammer-Printer führt. **Vorschau** zeigt sie (`Shift+N`). **Notizen exportieren** speichert sie.
*   **Auto-Belichtung / Kontrast**: **Beim Export festschreiben** fixiert die automatische Helligkeit und den Kontrast jedes exportierten Bildes, damit sie sich später nicht ändern. **In Rolle festschreiben** tut das jetzt für jedes sichtbare Bild.
*   **Bearbeitungs-Sidecar-Dateien**: **Beim Export speichern** schreibt neben jede Quelle eine `.negpy`-Datei mit der Bearbeitung. **Sidecar-Dateien exportieren** schreibt sie für alle sichtbaren Bilder. Rechtsklick auf ein Bild → **Bearbeitung aus Sidecar-Datei laden…** liest eine zurück.
