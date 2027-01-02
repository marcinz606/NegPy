# Guida utente di NegPy: riquadri con i nomi «Digitale» dei controlli

Un riquadro che qui non compare è uguale nei due gruppi di nomi e viene da USER_GUIDE.it.md. Ogni marcatore contiene l'hash del riquadro inglese in USER_GUIDE.digital.en.md.

<!-- panel:analysis src:f255f05d -->
## 3. Lettura dell'analisi

Questa lettura descrive il fotogramma corrente mentre lo modifichi.

#### Grafico

*   **Curva**: la curva della carta, dal negativo (in orizzontale) alla stampa (in verticale). Più è ripida, più contrasto. **Negativo** e **Stampa** mostrano un istogramma ciascuno; **Entrambi** li mostra insieme. Passa il puntatore per seguire un tono fino alla sua zona.
*   **Forma d'onda**: la luminosità della stampa lungo il fotogramma.
*   **Parata**: rosso, verde e blu affiancati; un soggetto grigio si trova alla stessa altezza in tutti e tre. **Sovrapposizione Parata** mette i tre in un unico grafico.
*   **Vettorscopio**: i colori della stampa attorno a un punto centrale. Un gruppo decentrato è una dominante di colore.

**Log** mostra le aree piccole, come la tosatura.

**Sovrapposizione analisi** (il pulsante con il riquadro piccolo): il grafico sull'immagine mentre il riquadro è chiuso.

#### Tosatura

I triangoli avvisano del nero puro o del bianco puro nella stampa. **Sovrapposizione tosatura** (il pulsante a strisce) segna quelle parti sull'immagine. **Evidenziazione zona** (il pulsante a pennarello) mostra solo la zona sotto il puntatore sul fotogramma.

#### Zone e collocazione delle zone

La **scala di grigi a gradini** sotto la curva stampa 21 gradini di grigio; i segni bianchi racchiudono i gradini ancora distinti. I toni fuori stampano senza dettaglio e il grafico li colora. La **striscia delle zone** mostra quanta parte del fotogramma cade in ogni zona, da 0 (nero) a X (bianco). Fai doppio clic su di essa (o premi `Maiusc+Z`) per la **Sovrapposizione delle zone**, che colora l'immagine per zona.

Fai clic su una zona della striscia, poi su un punto dell'immagine, e quel punto stampa in quella zona. Un segnaposto imposta l'Esposizione; un secondo imposta anche il Contrasto. **Colloca le zone** (o Invio) applica il risultato; `Esc` annulla.

#### Letture

La riga sotto il grafico contiene le prime **Letture**; la sua freccia apre le altre. L'ambra è un avviso; passa sopra per i dettagli.

**Base della pellicola** (il mirino): fai clic sulla pellicola trasparente tra i fotogrammi per impostare la base da cui misurano le letture.

*   **Negativo**: piatto, normale o contrastato, con la sua gamma di densità (Δ).
*   **Mezzitoni**: fotogramma chiaro (positivo) o scuro (negativo), in stop.
*   **Nero**, **Bianco**: quota del negativo che stampa senza dettaglio.
*   **Tosatura**: quota della stampa che è nero puro, poi bianco puro.
*   **Tosatura della scansione**: quota di ogni canale al massimo dello scanner. Nessuna modifica la corregge; esponi la scansione di meno.
*   **Ripara**: quota dell'immagine riscritta dalla rimozione della polvere.
*   **Gamma cromatica**: quota che la stampante di prova non può stampare, durante la prova a video.

<!-- panel:basic src:7d12a5a6 -->
## Base: i controlli che servono alla maggior parte dei fotogrammi

La prima scheda sotto **Fotogramma**. Ogni controllo qui è lo stesso del suo riquadro, quindi una modifica appare in entrambi i posti.

*   **Auto**: NegPy imposta luminosità e contrasto di ogni fotogramma (Esposizione automatica e Contrasto automatico insieme).
*   **Prelievo BB**: fai clic su qualcosa nell'immagine che dovrebbe essere grigio, e NegPy corregge il colore.
*   **Striscia di prova**: dispone versioni più chiare, più scure, meno contrastate e più contrastate attorno alla foto. Fai clic su quella che preferisci.
*   **Ritaglio automatico**: trova i bordi dell'immagine e ritaglia su di essi.
*   **Esposizione**: quanto è chiara o scura la stampa. Più alto è più chiaro.
*   **Contrasto**: più alto dà più contrasto.
*   **Temperatura**: rende l'immagine più calda o più fredda.
*   **Saturazione di stampa**: intensità del colore nella stampa. 1 è invariato.
*   **Nitidezza**: rende più nitidi i dettagli.
*   **Supporto di stampa**: la carta su cui viene stampata l'immagine.

Quando questa scheda si apre, i riquadri Colore, Tono e Risposta della carta tornano a **Globale**, così questi controlli modificano l'intera immagine.

<!-- panel:tone src:8be3ea0e -->
## 5.1 Tono: luminosità e contrasto

Quanto è chiara o scura la stampa, e quanto contrasto ha.

*   **Esposizione** (Camera oscura: Densità di stampa): quanto è chiara o scura la stampa. Più alto è più chiaro.
*   **Contrasto** (Camera oscura: Gradazione ISO-R): più alto dà più contrasto; circa 0 è normale.
*   **Auto** (la bacchetta, anche sulla barra della scheda Esposizione): **Esposizione automatica** e **Contrasto automatico** impostano luminosità e contrasto per ogni fotogramma, così un rullino stampa in modo uniforme. Un cursore mostra poi il valore automatico: spostalo per regolarlo, fai doppio clic per tornare indietro. Fai clic destro sulla bacchetta per attivarli o disattivarli entrambi. Il menu Auto contiene anche:
    *   **Imposta obiettivi…**: la luminosità e il contrasto a cui punta Auto.
    *   **Fissa esposizione/contrasto automatici**: mantiene i valori automatici di questo fotogramma e disattiva Auto per esso.
    *   **Mantieni il nero**: quando schiarisci le ombre, i neri più profondi restano neri.
*   **Striscia di prova** (`Maiusc+T`): versioni attorno alla foto, più scure verso il basso e con più contrasto verso destra. Fai clic su una per spostarti lì, poi premi **Tieni**.
*   **Ombre** / **Alte luci** (Camera oscura: Densità delle ombre e delle alte luci; sezione sotto Esposizione): schiariscono o scuriscono solo le ombre o le alte luci. Più alto è più chiaro.
*   **Contrasto ombre** / **Contrasto alte luci** (Camera oscura: Gradazione delle ombre e delle alte luci; sezione sotto Contrasto): contrasto solo nelle ombre o solo nelle alte luci.
*   **Punto del bianco** / **Punto del nero**: quanto presto le parti chiare raggiungono il bianco e le parti scure il nero. Più alto schiarisce quell'estremo; più basso lo scurisce.
*   **Effetti** (Camera oscura: Aiuti alla stampa; sezione ripiegabile):
    *   **Dettaglio alte luci** (Camera oscura: Prelampeggiatura): recupera il dettaglio nelle zone più luminose. L'intera immagine diventa un po' più scura, quindi dopo alza l'Esposizione.
    *   **Diffusione**: un alone morbido; le zone scure si espandono in quelle chiare.
    *   **Mappatura tonale locale** (Camera oscura: Maschera di contrasto): apre le grandi zone scure e trattiene quelle grandi e chiare, conservando il dettaglio fine. Gli scanner Fujifilm Frontier ottengono un effetto simile con HyperTone. Le zone lontane dal grigio medio cambiano di più, quindi un fotogramma a basso contrasto cambia poco.
*   **Globale / R / G / B**: R, G o B applica i contrasti e i punti a un solo colore, per una dominante diversa tra ombre e alte luci.

<!-- panel:color src:b7ce8418 -->
## 5.2 Colore: bilanciamento del bianco e dominanti

Questo riquadro (Camera oscura: Filtratura) corregge il colore della stampa, come fanno i filtri colorati di un ingranditore da camera oscura. **Globale / Ombre / Alte luci** applica i controlli del colore all'intera immagine, oppure soprattutto alle sue parti scure o chiare.

*   **AWB ML** (negativo a colori): bilanciamento del bianco automatico. Un modello scaricato legge il colore della luce e lo corregge, per esempio sotto un cielo velato. **Intensità** stabilisce quanto. Gli altri controlli si aggiungono a questo. Per attivarlo o disattivarlo su più foto, fai clic destro su di esse nella striscia della pellicola. Quando lo attivi, **Temperatura** e gli altri colori tornano a neutro, come con i comandi **AWB ML del fotogramma** e **AWB ML del rullino**. Questi lo eseguono di nuovo ogni volta.
*   **Prelievo BB**: fai clic su qualcosa nell'immagine che dovrebbe essere grigio, e NegPy corregge il colore per renderlo grigio.
*   **Temperatura**: rende l'immagine più calda o più fredda.
*   **Rosso/Ciano**, **Verde/Magenta**, **Blu/Giallo** (Camera oscura: Ciano, Magenta, Giallo): spostano il colore verso l'uno o verso l'altro.
*   **Ventaglio di prove** (`Maiusc+F`): dispone sei colori leggermente diversi attorno alla foto. Fai clic su quello che sembra giusto, poi premi **Tieni**. Può cambiare tutta la foto, o soprattutto le ombre o le alte luci.
*   **Rimozione della dominante**: rimuove una dominante di colore diversa tra le parti scure e chiare dell'immagine. Parte da 0,5 (metà) sui negativi a colori e da 0 sulle diapositive. Foglie, cielo e acqua non contano come grigio, quindi mantengono il loro colore.
*   **Filtro**: un filtro colorato, come sull'obiettivo della fotocamera per la pellicola in bianco e nero. Compare solo su un negativo a colori o una diapositiva a colori in B/N, e sostituisce i controlli precedenti. Ogni filtro scurisce i colori opposti al proprio. Giallo n. 8, Giallo intenso n. 15, Arancione n. 21 e Rosso n. 25 scuriscono un cielo blu, passo dopo passo. Il rosso rende anche scure le foglie e pallida la pelle. Giallo-verde n. 11 e Verde n. 58 schiariscono le foglie e scuriscono la pelle. Nessuno dà l'aspetto di una normale pellicola in bianco e nero.

<!-- panel:paper src:8d3a398d -->
## 5.3 Risposta della carta: la carta

La carta su cui viene stampata l'immagine, e il modo in cui trasforma la luce in toni dal nero al bianco.

*   **Supporto di stampa**: la carta. Una carta reale stabilisce la curva di contrasto e i colori in base ai dati del produttore. **Digitale (Adobe RGB)**, quella predefinita, è una carta ideale. **Digitale (Pakon)** ha i colori di uno scanner da laboratorio Pakon. **Digitale (Frontier)** ha i colori e la curva di contrasto di una scansione da laboratorio Fujifilm Frontier. **Digitale (Nikon Scan)** ha quelli di Nikon Scan, il software degli scanner per pellicola Nikon Coolscan.
*   **Striscia di prova della carta** (il pulsante a righe): stampa la foto su ogni carta, nei gruppi dell'elenco Supporto di stampa. Fai clic su una carta per usarla, poi premi **Tieni**. Un doppio clic fa entrambe le cose.
*   **Saturazione di stampa** (Camera oscura: Separazione dei coloranti): intensità del colore nella stampa. 1 è invariato. **Protezione dei colori** (Camera oscura: Smorzamento della separazione) applica più modifica ai colori spenti e meno a quelli intensi. **Saturazione** nella scheda Aspetto cambia invece tutti i colori in modo uniforme.
*   **Bianco carta**: mostra il bianco di una carta reale, un po' più scuro del bianco puro.
*   **Nero carta**: mostra il nero di una carta reale, un po' più chiaro del nero puro.
*   **Forma della curva** (sezione ripiegabile):
    *   **Contrasto mezzitoni** (Camera oscura: Incisività): contrasto dei mezzitoni. Il nero e il bianco non si spostano.
    *   **Morbidezza ombre** (Camera oscura: Piede): modella il passaggio delle ombre al nero. Positivo lo ammorbidisce e apre le ombre, negativo lo rende più duro. Il nero non si sposta.
    *   **Morbidezza alte luci** (Camera oscura: Spalla): modella il passaggio delle alte luci al bianco. Positivo lo ammorbidisce, negativo lo rende più duro e può perdere dettaglio. Il bianco non si sposta.
*   **Globale / R / G / B**: R, G o B applica i controlli della curva a un solo strato di colore.

<!-- panel:local src:510facee -->
## 5.4 Schermatura e bruciatura: schiarire o scurire alcune aree

Disegna una forma, poi rendi solo quell'area più chiara (schermatura) o più scura (bruciatura). Una diapositiva non usa questo riquadro, ma le sue maschere restano.

*   **Disegna**: fai clic per collocare i punti. Fai doppio clic, premi Invio o fai clic vicino al punto iniziale per chiudere la forma. Trascina un punto per spostarlo, fai clic su un "+" di un lato per aggiungerne uno, e clic destro su un punto per eliminarlo.
*   **Ovale**: trascina un ovale. Le sue maniglie lo spostano, lo allungano e lo ruotano.
*   **Cartoncino**: una bruciatura che sfuma, come un cartoncino mosso sopra la carta. Trascina dal bordo a piena intensità (linea continua) fino al punto in cui finisce (linea tratteggiata).
*   **Elenco delle maschere**: fai clic su una maschera per selezionarla. Le sue icone la attivano o disattivano, la invertono (agisce ovunque tranne al suo interno), ne mostrano il contorno o la eliminano. I controlli della maschera selezionata compaiono sotto l'elenco.
*   **Bruciatura**: positivo scurisce l'area, negativo la schiarisce. L'unità è lo stop: +1 raddoppia la luce.
*   **Sfumatura**: quanto è morbido il bordo.
*   **Contrasto** (Camera oscura: Gradazione): contrasto all'interno della maschera. Positivo dà più contrasto.
*   **Dettaglio alte luci** (Camera oscura: Lampo): recupera il dettaglio nelle zone chiare all'interno della maschera.
*   **Colore** (Camera oscura: Filtratura; sezione ripiegabile): **Rosso/Ciano**, **Verde/Magenta** e **Blu/Giallo** cambiano il colore solo all'interno della maschera, in aggiunta alla scheda Colore. Alza Blu/Giallo per scaldare un'ombra blu. Il bianco e nero non la usa.
*   **Limite tonale**: **Alte luci** o **Ombre** fa agire la maschera solo sui toni più chiari o più scuri di **Zona tonale** (0 è il nero, V il grigio medio, X il bianco). Una bruciatura del cielo si ferma così alla linea dell'orizzonte. **Morbidezza tonale** stabilisce quanto gradualmente inizia.

**Note di stampa** (`Maiusc+N`) segna le maschere sull'immagine con i loro numeri e valori, come fanno gli appunti di uno stampatore.

<!-- panel:lab src:4714795f -->
## 6.1 Lab: colore e dettaglio

Le regolazioni che uno scanner da laboratorio fa dopo la stampa.

*   **Saturazione** (Camera oscura: Croma): intensità del colore. 1 è invariato, 0 è bianco e nero.
*   **Protezione dell'incarnato**: evita che gli incarnati diventino troppo intensi di colore.
*   **Riduzione rumore cromatico**: rimuove i puntini colorati. La grana della pellicola resta. È attiva a 2,5 per la pellicola a colori.
*   **Nitidezza**: rende più nitidi i dettagli senza bordi colorati. La sua sezione contiene **Metodo** (Maschera di nitidezza rende i contorni più netti; Deconvoluzione annulla la sfocatura dello scanner), **Raggio** (la dimensione del dettaglio, in pixel esportati; valutalo in **Dimensioni di esportazione** o con il **Focometro**) e **Mascheratura** (rende nitidi solo i contorni, così cielo e pelle restano uniformi).
*   **Mascheratura automatica** (la bacchetta accanto a Metodo, anche nell'intestazione della scheda): imposta la Mascheratura in base alla grana di ogni fotogramma. Mascheratura mostra il valore in uso, e un trascinamento lo sposta in su o in giù da lì. Un'esportazione misura di nuovo la grana alle proprie dimensioni.
*   **Chiarezza** (Camera oscura: CLAHE): contrasto locale, per far emergere i dettagli. Valori forti possono sembrare innaturali.
*   **Riduzione grana**: attenua la grana della pellicola e conserva i bordi. Misura la grana di ogni scansione, quindi un solo valore va bene per qualsiasi pellicola o scanner. L'effetto si vede con lo zoom al 100%. Con l'accelerazione GPU disattivata usa **Dimensioni di esportazione** o il **Focometro**. A 0 è disattivata.
*   **Bagliore** (sezione Effetti): un alone morbido attorno alle zone luminose, come la messa a fuoco morbida di uno scanner da minilab.
*   **Alonatura** (sezione Effetti): un alone rosso attorno alle zone luminose, come danno alcune pellicole.

<!-- panel:finish src:b484cc10 -->
## 7.2 Rifinitura: vignettatura, portanegativi, bordo

Come viene presentata la stampa. Gli altri cursori di ogni effetto compaiono quando il suo primo cursore non è a 0.

*   **Vignettatura**: **Quantità** (Camera oscura: Bruciatura) schiarisce (positivo) o scurisce (negativo) i bordi. **Dimensioni** stabilisce fin dove si estende. **Arrotondamento** va dalla forma rotonda (0) alla forma della stampa (1).
*   **Portanegativi limato**: **Larghezza** disegna una cornice nera irregolare attorno all'immagine, come fa un portanegativi da camera oscura limato per allargarlo. **Ruvidità**, **Riflesso** (un alone grigio fuori dalla cornice) e **Angoli** la modellano.
*   **Bordo**: **Larghezza** mette un passe-partout attorno alla stampa. **Peso inferiore** rende più largo il lato inferiore, come in un passe-partout da cornice. **Colore**: **Bianco carta** si adegua alla carta, **Personalizzato** usa un colore che scegli.

<!-- panel:film src:9c1cc508 -->
## 10.1 Configurazione

Che pellicola è e come l'hai scansionata. Queste scelte decidono quali riquadri e controlli compaiono.

*   **Colore / B/N / Diapositiva**: negativo a colori (C-41), una stampa in bianco e nero, oppure diapositiva (E-6 e simili). B/N stampa qualsiasi negativo in bianco e nero. Su un negativo a colori, il riquadro Colore offre allora un Filtro di contrasto.
*   **Positivo** (solo Diapositiva): per un file che è già un positivo, come una stampa scansionata o l'esportazione di un'altra app. NegPy salta allora inversione e misurazione. Una diapositiva che non è un RAW di fotocamera, come una scansione TIFF, JPEG, JXL, DNG di scanner o Pakon, Noritsu, Coolscan o Flextight, parte come Positivo. Anche una fusione HDR o un'unione di questi file parte come Positivo. Per una scansione sbiadita, usa il riquadro Ripristino dello sbiadimento.
*   **Diapositiva B/N** (solo Diapositiva): rende la diapositiva in bianco e nero, per pellicole invertibili B/N come la Scala. Una diapositiva a colori riceve allora il Filtro.
*   **Codifica** (TIFF positivo): come i campioni codificano la luce. **Auto** legge il profilo ICC del file, altrimenti presuppone lineare sopra gli 8 bit e sRGB a 8 bit. **Lineare** è l'uscita lineare di uno scanner, come Nikon Scan con la gestione del colore disattivata. **2,2** è una gamma 2,2 con primari Adobe RGB.
*   **Scansionato con** (sezione ripiegabile): come hai scansionato questo fotogramma.
*   **Fotocamera / Scanner per pellicola**: con cosa è stato scansionato questo fotogramma, letto dal file finché non ne scegli uno. La scelta imposta anche lo scanner della scheda Scansione. Senza fotogrammi aperti, imposta la prossima scansione.
*   **Luce bianca / Luce a banda stretta** (non per un negativo B/N): la luce dietro il negativo, come un visore luminoso (bianca) o uno Scanlight (banda stretta). La scelta vale anche come luce per i nuovi file.
*   **Bilanciamento del bianco** (fotocamera): **Bil. bianco fotocamera** usa il bilanciamento del bianco della fotocamera. **RAW lineare** decodifica in modo neutro, per la luce a banda stretta. Fotocamera e Luce lo impostano.
*   **Usa su tutto il rullino**: dà a ogni fotogramma del rullino le scelte di questo fotogramma.
*   **Orienta il rullino**: ruota ogni fotogramma nel verso giusto (§4.2).
*   **AWB ML del rullino** (negativo a colori): attiva AWB ML per ogni negativo a colori (§5.2).

Ogni fotogramma conserva le proprie scelte, quindi un rullino può mescolare fotogrammi da fotocamera e da scanner per pellicola. Una scelta cambia i fotogrammi selezionati e mantiene un supporto di stampa che hai scelto tu.

Una fotocamera mostra Decodifica RAW e Ottica. Con luce a banda stretta mostra anche Tricromia e Calibrazione.

<!-- panel:process src:e44b2bfe -->
## 10.4 Misurazione: negativo → positivo

Per trasformare un negativo in un positivo, NegPy ne misura le parti più scure e più chiare (i punti del nero e del bianco) e il colore della pellicola. Questi controlli stabiliscono cosa misura.

*   **Misura da solo**: toglie questo fotogramma, o ogni fotogramma selezionato, dalla media del rullino o della scena e lo misura da solo, dal suo ritaglio attuale.
*   **Disegna regione**: disegna un'area, e NegPy misura solo quell'area. Fai doppio clic al suo interno o premi `Invio` per confermare, e `Esc` ripristina la regione precedente. **×** la cancella.
*   **Margine di analisi**: ignora un bordo attorno al fotogramma durante la misurazione, così i bordi della pellicola e i supporti non contano.
*   **Tosatura**: quanta parte della stampa è nero puro o bianco puro.
*   **Blocca limiti**: mantiene i punti del nero e del bianco di questo fotogramma, anche quando cambiano il ritaglio o l'Analisi del rullino.
*   **Tosatura della gamma di luma** (sezione ripiegabile): quanto strettamente vengono impostati il nero e il bianco. Positivo dà più contrasto, per negativi densi o velati. Negativo conserva più dettaglio nelle ombre e nelle alte luci.
*   **Tosatura colore** (sezione ripiegabile): quanto strettamente viene impostato il bilanciamento del colore.
*   **Dmin** / **Dmax** (sezione Scegli a mano): per un fotogramma che NegPy misura male. Fai clic su **Dmin**, poi sulla base della pellicola o sull'ombra più profonda, per impostare il punto del nero. Fai clic su **Dmax**, poi sull'alta luce più brillante, per impostare il punto del bianco. Ogni **×** cancella il proprio punto. Entrambi sono disattivati mentre il fotogramma stampa sulla media del rullino.

Una **diapositiva** non richiede inversione: i controlli tonali modellano direttamente l'immagine. Esposizione automatica e Contrasto automatico partono disattivati; attivali per una diapositiva sbiadita. Su una diapositiva, Disegna regione stabilisce l'area misurata da Stima, Rimuovi macchia, Rimozione della dominante, Esposizione automatica e Contrasto automatico. Disegnala prima di fare clic su Stima.

<!-- panel:export_alongside src:8a9ae6c4 -->
## Accanto alle esportazioni

File aggiuntivi accanto alla stampa. Ognuno ha un interruttore a sinistra e un'azione una tantum a destra.

*   **Note di stampa**: una copia annotata del fotogramma con la sua schermatura e bruciatura e le impostazioni di stampa, come quella che conserva uno stampatore in camera oscura. **Anteprima** la mostra (`Maiusc+N`); **Esporta note** la salva.
*   **Esposizione / contrasto automatici**: **Fissa all'esportazione** fissa la luminosità e il contrasto automatici di ogni fotogramma esportato, così non cambiano in seguito. **Fissa sul rullino** lo fa subito per ogni fotogramma visibile.
*   **File collaterali di modifica**: **Salva all'esportazione** scrive accanto a ogni sorgente un file `.negpy` con la modifica. **Esporta file collaterali** li scrive per tutti i fotogrammi visibili. Clic destro su un fotogramma → **Carica modifica da file collaterale…** ne rilegge uno.
