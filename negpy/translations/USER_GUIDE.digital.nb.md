# NegPy brukerveiledning: panelene med kontrollnavnene «Digital»

Et panel som ikke står her, er likt i begge navnesettene og kommer fra USER_GUIDE.nb.md. Hver markør har hashen til det engelske Digital-panelet.

<!-- panel:analysis src:f255f05d -->
## 3. Analyseavlesning

Denne avlesningen beskriver det gjeldende bildet mens du redigerer.

#### Diagram

*   **Kurve**: papirets kurve, fra negativet (bortover) til kopien (oppover). Brattere betyr mer kontrast. **Negativ** og **Kopi** viser hvert sitt histogram; **Begge** viser begge. Hold pekeren over for å følge en tone til sonen.
*   **Bølgeform**: lysheten i kopien over bildet.
*   **Parade**: rød, grønn og blå side om side; et grått motiv ligger i samme høyde i alle tre. **Paradeoverlegg** legger de tre i ett plott.
*   **Vektorskop**: fargene i kopien rundt et midtpunkt. En klynge utenfor midten er et fargestikk.

**Log** viser små områder, som klipping.

**Analyseoverlegg** (knappen med den lille rammen): diagrammet på bildet mens kortet er lukket.

#### Klipping

Trekanter advarer om helt svart eller helt hvitt i kopien. **Klippeoverlegg** (knappen med stripene) markerer disse delene på bildet. **Soneutheving** (markørknappen) viser bare sonen under pekeren på bildet.

#### Soner og soneplassering

**Gråkilen** under kurven kopierer 21 grå trinn; hvite merker omslutter trinnene som fortsatt skilles. Toner utenfor kopieres uten detaljer, og diagrammet fargelegger dem. **Sonestripen** viser hvor mye av bildet som havner i hver sone, fra 0 (svart) til X (hvit). Dobbeltklikk den (eller trykk `Shift+Z`) for **soneoverlegget**, som farger bildet etter sone.

Klikk en sone på stripen, og så et punkt på bildet, så kopieres punktet i den sonen. Én nål angir Eksponering; en andre angir også Kontrast. **Plasser soner** (eller Enter) bruker resultatet; `Esc` avbryter.

#### Avlesninger

Linjen under diagrammet har de første **Avlesninger**; pilen åpner resten. Gult er en advarsel; hold pekeren over for detaljer.

**Filmbase** (trådkorset): klikk den klare filmen mellom bildene for å angi basen avlesningene måler fra.

*   **Negativ**: flatt, normalt eller kontrastrikt, med tetthetsomfanget (Δ).
*   **Mellomtoner**: lyst (positiv) eller mørkt (negativ) bilde, i blendertrinn.
*   **Svart**, **Hvit**: andel av negativet som kopieres uten detaljer.
*   **Klipping**: andel av kopien som er helt svart, og så helt hvit.
*   **Skanneklipping**: andel av hver kanal ved skannerens maksimum. Ingen redigering retter det; eksponer skanningen lavere.
*   **Reparer**: andel av bildet som støvfjerningen skrev om.
*   **Fargeomfang**: andel som prøveskriveren ikke kan gjengi, under prøvetrykk på skjerm.

<!-- panel:basic src:7d12a5a6 -->
## Grunnleggende: kontrollene de fleste bilder trenger

Den første fanen under **Bilde**. Hver kontroll her er den samme som på sitt eget kort, så en endring vises begge steder.

*   **Auto**: NegPy angir lyshet og kontrast for hvert bilde (Autoeksponering og Autokontrast sammen).
*   **Velg WB**: klikk på noe i bildet som skal være grått, så korrigerer NegPy fargen.
*   **Prøvestripe**: legger lysere, mørkere, mindre og mer kontrastrike versjoner rundt bildet. Klikk den du liker.
*   **Autobeskjær**: finner kantene i bildet og beskjærer etter dem.
*   **Eksponering**: hvor lys eller mørk kopien er. Høyere er lysere.
*   **Kontrast**: høyere gir mer kontrast.
*   **Temperatur**: gjør bildet varmere eller kaldere.
*   **Kopimetning**: fargestyrke i kopien. 1 er uendret.
*   **Skarphet**: gjør detaljene skarpere.
*   **Kopipapir**: papiret bildet kopieres på.

Når denne fanen åpnes, går kortene Farge, Tone og Papirrespons tilbake til **Global**, så disse kontrollene endrer hele bildet.

<!-- panel:tone src:8be3ea0e -->
## 5.1 Tone: lyshet og kontrast

Hvor lys eller mørk kopien er, og hvor mye kontrast den har.

*   **Eksponering** (Mørkerom: Kopitetthet): hvor lys eller mørk kopien er. Høyere er lysere.
*   **Kontrast** (Mørkerom: ISO-R-gradering): høyere gir mer kontrast; omtrent 0 er normalt.
*   **Auto** (tryllestaven, også på linjen i fanen Eksponering): **Autoeksponering** og **Autokontrast** angir lyshet og kontrast for hvert bilde, så en rull kopieres jevnt. En glidebryter viser da den automatiske verdien: flytt den for å justere, og dobbeltklikk den for å gå tilbake. Høyreklikk tryllestaven for å slå begge på eller av. Auto-menyen har også:
    *   **Angi mål…**: lysheten og kontrasten Auto sikter mot.
    *   **Bak inn autoeksponering/-kontrast**: beholder de automatiske verdiene for dette bildet og slår av Auto for det.
    *   **Hold svart**: når du gjør skyggene lysere, forblir de dypeste svarttonene svarte.
*   **Prøvestripe** (`Shift+T`): versjoner rundt bildet, mørkere nedover og med mer kontrast mot høyre. Klikk en for å gå dit, og trykk så **Behold**.
*   **Skygger** / **Høylys** (Mørkerom: Skyggetetthet og Høylystetthet; folden under Eksponering): gjør bare skyggene eller høylysene lysere eller mørkere. Høyere er lysere.
*   **Skyggekontrast** / **Høylyskontrast** (Mørkerom: Skyggegradering og Høylysgradering; folden under Kontrast): kontrast bare i skyggene eller høylysene.
*   **Hvitpunkt** / **Svartpunkt**: hvor tidlig de lyse delene når hvitt og de mørke delene når svart. Høyere gjør den enden lysere; lavere gjør den mørkere.
*   **Effekter** (Mørkerom: Kopieringshjelpemidler; fold):
    *   **Høylysdetaljer** (Mørkerom: Forbelysning): henter tilbake detaljer i de lyseste områdene. Hele bildet blir litt mørkere, så øk Eksponering etterpå.
    *   **Diffusjon**: en myk glød; mørke områder sprer seg inn i lyse.
    *   **Lokal tonemapping** (Mørkerom: Kontrastmaske): åpner store mørke områder og holder tilbake store lyse, og beholder fine detaljer. Fujifilm Frontier-skannere får en lignende virkning med HyperTone. Områder langt fra mellomgrå endres mest, så et bilde med lav kontrast endres lite.
*   **Global / R / G / B**: R, G eller B bruker kontrastkontrollene og punktene på bare én farge, for et fargestikk som er ulikt i skygger og høylys.

<!-- panel:color src:b7ce8418 -->
## 5.2 Farge: hvitbalanse og fargestikk

Dette kortet (Mørkerom: Filtrering) korrigerer fargen i kopien, slik fargefiltrene i et forstørrelsesapparat i mørkerommet gjør. **Global / Skygger / Høylys** bruker fargekontrollene på hele bildet, eller mest på de mørke eller lyse delene.

*   **ML-AWB** (fargenegativ): automatisk hvitbalanse. En nedlastet modell leser fargen på lyset og korrigerer den, for eksempel under en disig himmel. **Styrke** bestemmer hvor mye. De andre kontrollene virker i tillegg. Høyreklikk flere bilder i filmstripen for å slå den av eller på for alle. Når du slår den på, settes **Temperatur** og de andre fargene til nøytral, som med kommandoene **ML-AWB for bildet** og **ML-AWB for rullen**. De kjører den på nytt hver gang.
*   **Velg WB**: klikk på noe i bildet som skal være grått, så korrigerer NegPy fargen slik at det blir grått.
*   **Temperatur**: gjør bildet varmere eller kaldere.
*   **Rød/cyan**, **Grønn/magenta**, **Blå/gul** (Mørkerom: Cyan, Magenta, Gul): forskyver fargen mot den ene eller den andre.
*   **Fargering** (`Shift+F`): legger seks litt ulike farger rundt bildet. Klikk den som ser riktig ut, og trykk så **Behold**. Den kan endre hele bildet, eller mest skyggene eller høylysene.
*   **Fjerning av fargestikk**: fjerner et fargestikk som er ulikt i de mørke og lyse delene av bildet. Den starter på 0,5 (halvparten) for fargenegativer og på 0 for dias. Blader, himmel og vann regnes ikke som grått, så de beholder fargen.
*   **Filter**: et farget filter, som på kameraobjektivet for svart-hvitt-film. Det vises bare for et fargenegativ eller fargedias i S/H, og erstatter kontrollene ovenfor. Hvert filter gjør fargene motsatt av sin egen mørkere. Gul #8, Dyp gul #15, Oransje #21 og Rød #25 gjør en blå himmel mørkere, trinn for trinn. Rød gjør også blader mørke og hud blek. Gulgrønn #11 og Grønn #58 gjør blader lysere og hud mørkere. Ingen gir utseendet til en vanlig svart-hvitt-film.

<!-- panel:paper src:8d3a398d -->
## 5.3 Papirrespons: papiret

Papiret bildet kopieres på, og hvordan det gjør lys om til toner fra svart til hvitt.

*   **Kopipapir**: papiret. Et ekte papir angir kontrastkurven og fargene ut fra produsentens data. **Digital (Adobe RGB)**, standarden, er et ideelt papir. **Digital (Pakon)** har fargene til en Pakon-laboratorieskanner. **Digital (Frontier)** har fargene og kontrastkurven til en laboratorieskanning fra Fujifilm Frontier. **Digital (Nikon Scan)** har dem fra Nikon Scan, programvaren til Nikon Coolscan-filmskannerne.
*   **Prøvestripe for papir** (den stripete knappen): kopierer bildet på hvert papir, i gruppene fra listen Kopipapir. Klikk et papir for å bruke det, og trykk så **Behold**. Et dobbeltklikk gjør begge deler.
*   **Kopimetning** (Mørkerom: Fargestoffseparasjon): fargestyrke i kopien. 1 er uendret. **Fargebeskyttelse** (Mørkerom: Separasjonsdemping) legger mer av endringen på matte farger og mindre på sterke. **Metning** i fanen Utseende endrer i stedet alle farger likt.
*   **Papirhvitt**: viser hvitfargen til ekte papir, litt mørkere enn rent hvitt.
*   **Papirsvart**: viser svarttonen til ekte papir, litt lysere enn rent svart.
*   **Kurveform** (fold):
    *   **Mellomtonekontrast** (Mørkerom: Snap): kontrast i mellomtonene. Svart og hvitt flytter seg ikke.
    *   **Skyggemykhet** (Mørkerom: Tå): former hvordan skyggene går over i svart. Positiv gjør overgangen mykere og åpner skyggene, negativ gjør den hardere. Svart flytter seg ikke.
    *   **Høylysmykhet** (Mørkerom: Skulder): former hvordan høylysene går over i hvitt. Positiv gjør overgangen mykere, negativ gjør den hardere og kan miste detaljer. Hvitt flytter seg ikke.
*   **Global / R / G / B**: R, G eller B bruker kurvekontrollene på ett fargelag.

<!-- panel:local src:510facee -->
## 5.4 Skygging og etterbelysning: gjør områder lysere eller mørkere

Tegn en form, og gjør så bare det området lysere (skygging) eller mørkere (etterbelysning). Et dias bruker ikke dette kortet, men maskene blir stående.

*   **Tegn**: klikk for å plassere punkter. Dobbeltklikk, trykk Enter eller klikk nær starten for å lukke formen. Dra et punkt for å flytte det, klikk en "+" på en kant for å legge til et, og høyreklikk et punkt for å slette det.
*   **Oval**: dra ut en oval. Håndtakene flytter, strekker og dreier den.
*   **Kort**: en etterbelysning som toner ut, som et kort som flyttes over papiret. Dra fra kanten med full styrke (heltrukket linje) til der den slutter (stiplet linje).
*   **Maskeliste**: klikk en maske for å velge den. Ikonene slår den på eller av, inverterer den (virker overalt unntatt innenfor den), viser omrisset eller sletter den. Kontrollene for den valgte masken vises under listen.
*   **Etterbelysning**: positiv gjør området mørkere, negativ gjør det lysere. Enheten er blendertrinn: +1 dobler lyset.
*   **Mykning**: hvor myk kanten er.
*   **Kontrast** (Mørkerom: Gradering): kontrast innenfor masken. Positiv gir mer kontrast.
*   **Høylysdetaljer** (Mørkerom: Forbelysning): henter tilbake detaljer i lyse områder innenfor masken.
*   **Farge** (Mørkerom: Filtrering; fold): **Rød/cyan**, **Grønn/magenta** og **Blå/gul** endrer fargen bare innenfor masken, i tillegg til kortet Farge. Øk Blå/gul for å varme opp en blå skygge. Svart-hvitt bruker den ikke.
*   **Tonegrense**: **Høylys** eller **Skygger** får masken til å virke bare på toner lysere eller mørkere enn **Tonesone** (0 er svart, V mellomgrå, X hvit). En etterbelysning av himmelen stopper da ved horisonten. **Tonemykhet** angir hvor gradvis den starter.

**Kopieringsnotater** (`Shift+N`) markerer maskene på bildet med numre og verdier, slik notatene til en kopist gjør.

<!-- panel:lab src:4714795f -->
## 6.1 Lab: farge og detaljer

Justeringene en laboratorieskanner gjør etter kopien.

*   **Metning** (Mørkerom: Kroma): fargestyrke. 1 er uendret, 0 er svart-hvitt.
*   **Hudbeskyttelse**: hindrer at hudtoner får for sterk farge.
*   **Kromastøyreduksjon**: fjerner fargede prikker. Filmkornet blir stående. Den er på 2,5 for fargefilm.
*   **Skarphet**: gjør detaljer skarpere uten fargede kanter. Folden inneholder **Metode** (Uskarp maske gjør kantene skarpere; Dekonvolusjon opphever skannerens uskarphet), **Radius** (størrelsen på detaljene, i eksporterte piksler; vurder den i **Eksportstørrelse** eller med **Kornfokuserer**) og **Maskering** (gjør bare kanter skarpere, så himmel og hud holder seg jevne).
*   **Automaskering** (tryllestaven ved siden av Metode, også i fanehodet): angir Maskering ut fra kornet i hvert bilde. Maskering viser verdien som brukes, og en dragning flytter den opp eller ned derfra. En eksport måler kornet på nytt i sin egen størrelse.
*   **Klarhet** (Mørkerom: CLAHE): lokal kontrast, for å få frem detaljer. Sterke verdier kan se unaturlige ut.
*   **Kornreduksjon**: jevner ut filmkornet og beholder kantene. Den måler kornet i hver skanning, så én verdi passer til enhver film og skanner. Effekten vises ved 100 % zoom. Når GPU-akselerasjon er av, bruker du **Eksportstørrelse** eller **Kornfokuserer**. Den er av ved 0.
*   **Glød** (folden Effekter): en myk glød rundt lyse områder, som den myke fokusen i en minilab-skanner.
*   **Halasjon** (folden Effekter): en rød glød rundt lyse områder, slik noen filmer gir.

<!-- panel:finish src:b484cc10 -->
## 7.2 Etterbehandling: vignett, negativholder, kant

Hvordan kopien presenteres. De andre glidebryterne for hver effekt vises når den første glidebryteren ikke er 0.

*   **Vignett**: **Styrke** (Mørkerom: Etterbelysning) gjør kantene lysere (positiv) eller mørkere (negativ). **Størrelse** angir hvor langt den når. **Rundhet** går fra rund (0) til formen på kopien (1).
*   **Filet negativholder**: **Bredde** tegner en grov svart ramme rundt bildet, slik en negativholder i mørkerommet som er filt bredere, gjør. **Ruhet**, **Lysspredning** (en grå glød utenfor rammen) og **Hjørner** former den.
*   **Kant**: **Bredde** legger et passepartout rundt kopien. **Vekt nederst** gjør den nedre kanten bredere, som på et passepartout til innramming. **Farge**: **Papirhvitt** tilpasser seg papiret, **Egendefinert** bruker en farge du velger.

<!-- panel:film src:9c1cc508 -->
## 10.1 Oppsett

Hva filmen er, og hvordan du skannet den. Disse valgene bestemmer hvilke kort og kontroller som vises.

*   **Farge / S/H / Dias**: fargenegativ (C-41), en svart-hvitt-kopi, eller dias (E-6 og lignende). S/H kopierer ethvert negativ i svart-hvitt. For et fargenegativ gir kortet Farge da et kontrastfilter.
*   **Positiv** (bare Dias): for en fil som allerede er et positiv, for eksempel en skannet kopi eller en eksport fra en annen app. NegPy hopper da over invertering og lysmåling. Et dias som ikke er en kamera-RAW, for eksempel en TIFF, JPEG, JXL, en skanner-DNG eller en skanning fra Pakon, Noritsu, Coolscan eller Flextight, starter som Positiv. En HDR-sammenslåing eller sammensying av slike filer starter også som Positiv. For en falmet skanning bruker du kortet Fargegjenoppretting.
*   **S/H-dias** (bare Dias): viser diaset i svart-hvitt, for svart-hvitt reversalfilm som Scala. Et fargedias får da filteret.
*   **Koding** (positiv TIFF): hvordan verdiene koder lys. **Auto** leser filens ICC-profil, og ellers lineær over 8 bit og sRGB ved 8 bit. **Lineær** er lineære utdata fra en skanner, for eksempel Nikon Scan med fargestyring av. **2.2** er gamma 2,2 i Adobe RGB-primærfarger.
*   **Skannet med** (fold): hvordan du skannet dette bildet.
*   **Kamera / Filmskanner**: hva dette bildet ble skannet med, lest fra filen til du velger noe. Et valg angir også skanneren i fanen Skann. Uten et åpent bilde setter det opp neste skanning.
*   **Hvitt lys / Smalbåndslys** (ikke for et S/H-negativ): lyset bak negativet, for eksempel en lysboks (hvitt) eller en Scanlight (smalbånd). Et valg er også lyset for nye filer.
*   **Hvitbalanse** (kamera): **Kamera-WB** bruker kameraets hvitbalanse. **Lineær RAW** dekoder nøytralt, for smalbåndslys. Kamera og Lys stiller den inn.
*   **Bruk på hele rullen**: gir hvert bilde på rullen valgene til dette bildet.
*   **Autoroter rullen**: snur alle bildene rett vei (§4.2).
*   **ML-AWB for rullen** (fargenegativ): slår på ML-AWB for hvert fargenegativ (§5.2).

Hvert bilde beholder sine egne valg, så en rull kan blande bilder fra kamera og filmskanner. Et valg endrer de valgte bildene og beholder et kopipapir du har valgt selv.

Et kamera viser RAW-dekoding og Optikk. Med smalbåndslys viser det også Trichrome og Kalibrering.

<!-- panel:process src:e44b2bfe -->
## 10.4 Lysmåling: negativ → positiv

For å gjøre et negativ om til et positiv måler NegPy de mørkeste og lyseste delene (svart- og hvitpunktet) og fargen på filmen. Disse kontrollene angir hva den måler.

*   **Mål alene**: tar dette bildet, eller hvert valgte bilde, ut av gjennomsnittet for rullen eller scenen og måler det for seg, fra den gjeldende beskjæringen.
*   **Tegn område**: tegn et område, så måler NegPy bare det området. Dobbeltklikk innenfor eller trykk `Enter` for å bekrefte, og `Esc` setter tilbake området du hadde før. **×** fjerner det.
*   **Analysebuffer**: ser bort fra en kant rundt bildet ved måling, så filmkanter og holdere ikke teller med.
*   **Klipping**: hvor mye av kopien som er helt svart eller helt hvit.
*   **Lås grenser**: beholder svart- og hvitpunktet for dette bildet, selv når beskjæringen eller rullanalysen endres.
*   **Luma-områdeklipping** (fold): hvor stramt svart og hvitt settes. Positiv gir mer kontrast, for tette eller tåkete negativer. Negativ beholder flere detaljer i skygger og høylys.
*   **Fargeklipping** (fold): hvor stramt fargebalansen settes.
*   **Dmin** / **Dmax** (folden Velg selv): for et bilde som NegPy måler dårlig. Klikk **Dmin**, og så filmbasen eller den dypeste skyggen, for å angi svartpunktet. Klikk **Dmax**, og så det lyseste høylyset, for å angi hvitpunktet. Hver **×** fjerner sitt eget punkt. Begge er av mens bildet kopieres etter rullens gjennomsnitt.

Et **dias** trenger ingen invertering: tonekontrollene former bildet direkte. Autoeksponering og autokontrast starter av; slå dem på for et falmet dias. På et dias angir Tegn område området som Beregn, Fjern flekk, Fjerning av fargestikk, Autoeksponering og Autokontrast måler. Tegn det før du klikker Beregn.

<!-- panel:export_alongside src:8a9ae6c4 -->
## Ved siden av eksportene

Ekstra filer ved siden av kopien. Hver har en bryter til venstre og en engangshandling til høyre.

*   **Kopieringsnotater**: en merket kopi av bildet med skygging og etterbelysning og kopiinnstillinger, slik en mørkeromskopist tar vare på. **Forhåndsvisning** viser den (`Shift+N`); **Eksporter notater** lagrer den.
*   **Autoeksponering / kontrast**: **Bak inn ved eksport** fastsetter den automatiske lysheten og kontrasten for hvert eksporterte bilde, så de ikke endres senere. **Bak inn i rullen** gjør det for hvert synlig bilde nå.
*   **Redigeringssidefiler**: **Lagre ved eksport** skriver en `.negpy`-fil med redigeringen ved siden av hver kilde. **Eksporter sidefiler** skriver dem for alle synlige bilder. Høyreklikk et bilde → **Last inn redigering fra sidefil…** leser en tilbake.
