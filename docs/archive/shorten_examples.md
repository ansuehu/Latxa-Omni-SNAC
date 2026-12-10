# `--shorten` examples

These pairs come from the test run (job 57285: dev split, shard 0, fp8 on 2 H100s). Each shows Latxa-70B's original answer and the `SHORTEN_PROMPT` rewrite (`--short-words 60`).

Results over the 363 rewritten turns:

- every rewrite ended normally (`stop`);
- the median length fell from 79 to 38 words, and the longest rewrite has 70;
- all 46 answers that had been cut off at `max_tokens` were rewritten into complete answers;
- 2 rewritten answers repeat a sentence, as example 9 shows.

## 1. `instruct_en_44092` turn 0 — too long, 67 → 35 words

**Question:** Kaixo, lagundu ahal didazu arrakastarako plan bat egiten?

**Original:**

> Noski, lagundu ahal dizut arrakastarako plan bat egiten. Lehenik eta behin, zehaztu behar dugu zertan nahi duzun arrakasta izan, adibidez, lanean, ikasketetan edo bizitza pertsonalean. Ondoren, helburu zehatz batzuk finkatu behar ditugu, epe labur, ertain eta luzerako. Gero, helburu horiek lortzeko behar diren urratsak eta ekintzak zerrendatu behar ditugu, eta epe batzuk jarri horiek betetzeko. Azkenik, garrantzitsua da plana berrikustea eta egokitzea, beharrezkoa bada. Nola hasten gara?

**Shortened:**

> Lagundu ahal dizut arrakastarako plan bat egiten. Lehenik eta behin, zehaztu behar dugu zertan nahi duzun arrakasta izan eta helburu zehatz batzuk finkatu. Ondoren, helburu horiek lortzeko behar diren urratsak eta ekintzak zerrendatu behar ditugu.

## 2. `instruct_en_68159` turn 0 — too long, 65 → 38 words

**Question:** Nola eragiten dio platanoaren umotasunak, badakizu, banana bread errezeta batean erabiltzen duzun platanoak, um..., amaitutako produktuaren testurari eta zaporeari?

**Original:**

> Platanoaren umotasunak eragin handia du banana bread errezeta batean lortzen den testuran eta zaporean. Platano helduek azukre natural gehiago dute, eta horrek ogiari gozotasuna ematen dio. Gainera, platano helduak bigunagoak dira, eta horrek ogiari hezetasuna eta leuntasuna ematen dizkio. Platano berdeek, aldiz, almidoi gehiago dute, eta horrek ogiari trinkotasuna eta testura lodiagoa ematen dizkio. Beraz, platano helduak erabiltzea gomendatzen da banana bread errezeta tradizional baterako.

**Shortened:**

> Platanoaren umotasunak eragin handia du banana bread errezeta batean lortzen den testuran eta zaporean. Platano helduek azukre natural gehiago dute, ogiari gozotasuna, hezetasuna eta leuntasuna emanez. Platano berdeek almidoi gehiago dute, ogiari trinkotasuna eta testura lodiagoa ematen diote.

## 3. `instruct_en_76328` turn 0 — too long, 71 → 38 words

**Question:** Zein gihar zehatz landu behar dira, badakizu, erresistentzia-entrenamenduarekin erresistentzia-errendimendua nabarmen hobetzeko? Eta zein erresistentzia-ariketa dira emaitza horiek lortzeko gomendatzen direnak?

**Original:**

> Erresistentzia-errendimendua hobetzeko, gihar zehatz batzuk landu behar dira erresistentzia-entrenamenduaren bidez. Gihar horiek dira beheko gorputzeko giharrak, bereziki koadrizepsa, bikiak, ipurmasailak eta gluteoak. Horiez gain, core edo gorputz-enborreko giharrak ere garrantzitsuak dira, hala nola abdominalsak eta bizkarreko giharrak.
>
> Erresistentzia-ariketa gomendagarrienak honako hauek dira: squats, deadlifts, lunges, leg press, leg extensions, leg curls, calf raises, step-ups, eta glute bridges. Ariketa kardiobaskularrak ere garrantzitsuak dira erresistentzia-errendimendua hobetzeko, hala nola korrika, txirrindularitza, igeriketa eta eliptikoa.

**Shortened:**

> Erresistentzia-errendimendua hobetzeko, beheko gorputzeko giharrak landu behar dira, bereziki koadrizepsa, bikiak, ipurmasailak eta gluteoak, baita core edo gorputz-enborreko giharrak ere. Squats, deadlifts, lunges, leg press, leg extensions, leg curls, calf raises, step-ups eta glute bridges dira ariketa gomendagarrienak.

## 4. `instruct_en_157847` turn 0 — too long, 105 → 39 words

**Question:** Makina ikaskuntzak benetan aurreikus ditzake etorkizuneko akzioen prezioak, badakizu, zehaztasun handiz? Eta zein algoritmo zehatz garatu dira, badakizu, arazo hau konpontzeko?

**Original:**

> Makina ikaskuntza erabil daiteke akzioen prezioen iragarpenak egiteko, baina zehaztasuna ez da beti handia izaten. Finantza merkatuak oso aldakorrak eta ezegonkorrak dira, eta hainbat faktorek eragiten dute akzioen prezioetan, hala nola ekonomiaren egoera, enpresaren emaitzak, munduko gertakariak eta inbertitzaileen sentimendua.
>
> Hainbat algoritmo garatu dira akzioen prezioak iragartzeko, besteak beste, erregresio lineala, erabaki-zuhaitzak, sare neuronalak, random forest eta gradient boosting. Algoritmo hauek historiako datuak erabiltzen dituzte ereduak identifikatzeko eta etorkizuneko prezioak iragartzeko.
>
> Hala ere, kontuan izan behar da finantza merkatuak oso konplexuak direla eta ez dagoela algoritmo perfekturik akzioen prezioak zehaztasun handiz iragartzeko. Gainera, merkatuak etengabe aldatzen dira, eta algoritmoek egokitu egin behar dute aldaketa horietara.

**Shortened:**

> Makina ikaskuntza erabil daiteke akzioen prezioen iragarpenak egiteko, baina zehaztasuna ez da beti handia izaten. Hainbat algoritmo garatu dira akzioen prezioak iragartzeko, hala nola erregresio lineala, erabaki-zuhaitzak eta sare neuronalak, baina ez dago algoritmo perfekturik merkatuaren konplexutasuna dela eta.

## 5. `instruct_en_174396` turn 0 — too long, 110 → 44 words

**Question:** Emango al dizkidazu adibide batzuk, badakizu, eskualde-aniztasunak ezegonkortasun politikoa eragin duen herrialdeetakoak, eta gero, ba, nola konpondu zuten arazoa?

**Original:**

> Bai, noski. Adibide bat Suitza da. Herrialde horrek lau hizkuntza ofizial ditu eta kultura-aniztasun handia du. Historikoki, aniztasun horrek gatazkak sortu zituen, baina suitzarrek konponbide bat aurkitu zuten: kantonamenduak sortu zituzten, bakoitza bere hizkuntza eta kulturarekin, eta horrek egonkortasun politikoa ekarri zuen.
>
> Beste adibide bat Belgika da. Herrialde horrek bi komunitate handi ditu, flandriarra eta valoniarra, eta horien arteko tentsioak izan dira historikoki. Belgikarrek konponbide bat aurkitu zuten federalismoaren bidez: estatu federal bat sortu zuten, non bi komunitateek autonomia handia duten.
>
> Azkenik, Kanada aipatu dezakegu. Herrialde horrek bi hizkuntza ofizial ditu, ingelesa eta frantsesa, eta kultura-aniztasun handia du. Kanadako gobernuak konponbide bat aurkitu zuen elebitasuna sustatuz eta gutxiengo linguistikoak babestuz.

**Shortened:**

> Suitza da adibide bat, lau hizkuntza ofizial eta kultura-aniztasun handia baititu. Historikoki, aniztasun horrek gatazkak sortu zituen, baina suitzarrek konponbide bat aurkitu zuten kantonamenduak sortuz, bakoitza bere hizkuntza eta kulturarekin. Belgika eta Kanada ere adibide dira, federalismoaren eta elebitasunaren bidez egonkortasun politikoa lortu baitzuten.

## 6. `instruct_en_104651` turn 0 — cut off at max_tokens, 106 → 43 words

**Question:** Kontatu ahal didazu diru-politikak inflazioa murrizteko izan zuen rolaz laurogeiko hamarkadan? Eta nola aldatu zuen horrek banku zentralen funtzionamendua?

**Original:**

> Laurogeiko hamarkadan, diru-politikak funtsezko rola izan zuen inflazioa murrizteko. Garai hartan, inflazio-tasa oso altuak ziren mundu osoko ekonomietan, eta banku zentralek interes-tasak igo zituzten inflazioa kontrolatzeko. Interes-tasen igoera horrek kontsumoa eta inbertsioa murriztu zituen, eta, ondorioz, inflazioa jaitsi egin zen.
>
> Paul Volcker AEBko Erreserba Federaleko presidenteak interes-tasak igotzeko politika zorrotza ezarri zuen, %20ra iritsi arte. Horrek AEBko ekonomia atzeraldi larri batean murgildu zuen, baina inflazioa %14tik %4ra jaistea lortu zuen.
>
> Diru-politikaren aldaketa horrek banku zentralen funtzionamendua aldatu zuen. Ordura arte, banku zentralek beren herrialdeetako ekonomiak sustatzea zuten helburu nagusi, eta inflazioa kontrolatzea bigarren mailako helburua zen. Baina laurogeiko hamarkadako esperientziaren ondoren, banku zentralek inflazioa kontrolatzea le

**Shortened:**

> Laurogeiko hamarkadan, diru-politikak funtsezko rola izan zuen inflazioa murrizteko, interes-tasak igoz kontsumoa eta inbertsioa murriztuz. Paul Volcker AEBko Erreserba Federaleko presidenteak interes-tasak %20ra igo zituen, AEBko ekonomia atzeraldi larri batean murgilduz, baina inflazioa %14tik %4ra jaitsiz. Ondorioz, banku zentralek inflazioa kontrolatzea lehenetsi zuten.

## 7. `instruct_en_46672` turn 0 — cut off at max_tokens, 103 → 36 words

**Question:** Kaixo ahal duzu, ba, hitzaldi-eskema bat sortu erretzearen osasun-eragin negatiboei buruz?

**Original:**

> Hitzaldi-eskema bat sortzeko, honako puntu hauek proposatzen dizkizut:
>
> I. Sarrera
>
> * Erretzearen osasun-eragin negatiboen garrantzia azpimarratu
>
> II. Erretzearen ondorioak osasunean
>
> * Biriketako minbizia eta beste minbizi mota batzuk
> * Gaixotasun kardiobaskularrak, hala nola bihotzeko infartuak eta iktusak
> * Biriketako gaixotasun kronikoak, esaterako, BGBK eta asma
>
> III. Erretzearen eragina gorputzeko beste organo batzuetan
>
> * Urdail-hesteetako arazoak, hala nola ultzera eta gastritisa
> * Hortzetako eta aho-barrunbeko arazoak, esaterako, txantxarra eta gingibitisa
> * Larruazaleko arazoak, adibidez, zahartze goiztiarra eta orbanak
>
> IV. Erretzearen eragina haurdunaldian eta haurrengan
>
> * Haurdunaldian zehar erretzearen arriskuak, hala nola erditze goiztiarra eta pisu baxua jaiotzean
> * Bigarren eskuko kearen arriskuak haurrengan, es

**Shortened:**

> Erretzearen osasun-eragin negatiboen hitzaldi-eskema honela laburbil daiteke: erretzeak minbiziak, gaixotasun kardiobaskularrak eta biriketako gaixotasun kronikoak eragiten ditu. Gorputzeko beste organoei ere eragiten die, urdail-hesteetako, hortzetako, aho-barrunbeko eta larruazaleko arazoak sortuz. Gainera, arriskuak dakartza haurdunaldian eta haurrengan.

## 8. `instruct_en_107015` turn 0 — cut off at max_tokens, 102 → 39 words

**Question:** Jakin nahi nuke, zenbaterainoko eragina duen garbiketa-maiztasunak kirol-arroparen bizitza erabilgarrian, eta zer egin dezaket gehiago iraun dezan?

**Original:**

> Kirol-arroparen garbiketa-maiztasunak eragin handia du haren bizitza erabilgarrian. Arropa maiz garbitzeak haren iraunkortasuna murriztu dezake, batez ere ehun sintetikoak badira. Garbigailuak eta lehorgailuak eragindako marruskadura eta beroak zuntzak hondatu ditzakete, eta horrek arroparen erosotasuna eta errendimendua kaltetu ditzake.
>
> Arropa ahalik eta gutxien garbitzea gomendatzen da, betiere higienea mantentzeko beharrezkoa den gutxieneko maiztasunarekin. Gainera, garbitzeko ur hotza erabiltzea eta lehorgailua saihestea gomendatzen da, aire zabalean lehortzea baita aukerarik onena.
>
> Bestalde, kirol-arroparen bizitza erabilgarria luzatzeko, garrantzitsua da arropa egoki gordetzea. Arropa tolestu edo zintzilikatu behar da, eta ez pilatu, zuntzak ez deformatzeko. Gainera, arropa leku fresko eta lehorrean gorde behar da, eguzki-argitik urrun.
>
> Azken

**Shortened:**

> Kirol-arroparen garbiketa-maiztasunak eragin handia du haren bizitza erabilgarrian, arropa maiz garbitzeak haren iraunkortasuna murriztu baitezake. Ahalik eta gutxien garbitzea gomendatzen da, ur hotzarekin eta lehorgailua saihestuz. Arropa egoki gordetzea ere garrantzitsua da, tolestuz edo zintzilikatuz, leku fresko eta lehorrean.

## 9. `instruct_en_16868` turn 4 — too long, repeats a sentence, 74 → 40 words

**Question:** Nola alderatzen da energia nuklearra beste energia mota batzuekin?

**Original:**

> Energia nuklearra beste energia mota batzuekin alderatuz, abantaila batzuk ditu, baina baita desabantaila batzuk ere. Alde batetik, energia nuklearrak ez du berotegi-efektuko gasik sortzen, eta, beraz, energia berriztagarriekin alderatuta, abantaila bat da. Hala ere, energia berriztagarriek, hala nola eguzki-energiak eta energia eolikoak, ez dute hondakin nuklearrik sortzen eta merkeagoak dira. Bestalde, energia nuklearra energia fosilekin alderatuta, abantaila da ez duela berotegi-efektuko gasik sortzen, baina energia fosilak merkeagoak dira eta ez dute hondakin nuklearrik sortzen.

**Shortened:**

> Energia nuklearrak ez du berotegi-efektuko gasik sortzen, energia berriztagarrien antzera. Hala ere, energia berriztagarriek ez dute hondakin nuklearrik sortzen eta merkeagoak dira. Energia nuklearrak ez du berotegi-efektuko gasik sortzen, baina energia fosilak merkeagoak dira eta ez dute hondakin nuklearrik sortzen.

In example 9 the rewrite says twice that nuclear energy produces no greenhouse gases, and its last sentence partly contradicts the original. This kind of failure is rare in the sample.
