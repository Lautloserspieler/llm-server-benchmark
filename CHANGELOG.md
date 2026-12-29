# Changelog

🇩🇪 Deutsch | [🇬🇧 English](CHANGELOG.en.md)

## Unreleased

### CI: Temporaere `pip-audit`-Ausnahme fuer ungefixte Pillow-CVE

- In `docker-image.yml`, `security.yml` und `release.yml` wird `CVE-2026-137940` (`pillow 13.0.0`, transitiv ueber `reportlab`) voruebergehend mit `--ignore-vuln CVE-2026-137940` ausgenommen, solange kein gepatchtes Pillow-Release auf PyPI vorliegt (`llmbench` nutzt `PIL.ImageMath` nicht).

### SGLang-Backend im Beta-Status (#205, #167)

- `sglang` ist jetzt in `backend_setup.SUPPORTED_BACKENDS`, `config.VALID_BACKENDS` (`tools.backend: sglang`, `tools.sglang_image` auf Tag + `@sha256` gepinnt) und im Setup (`backend_select`, `backend_model_select`, `model_catalog`, `vllm_setup.pull_selected_models`) auswaehlbar.
- `SglangBackend.capabilities` meldet die per Fake-HTTP-Server belegten Beta-Faehigkeiten (`endpoint`, `streaming`, `concurrency`, `long_context`, `oom_probe`), waehrend `kv_cache_observation`, `quantization` und `multi_model` `False` bleiben.
- `doctor`, `runner._tool_info`, `provenance`, `context_capability`, der `community-export`-Vertrag (inkl. JSON-Schemas) sowie die zweisprachige Dokumentation (`README*`, `ROADMAP*`, `docs/architecture/backends*`) unterstuetzen `sglang` im Beta-Status; die Hardwarequalifikation auf echter GPU (#206) steht noch aus.

### Lastprofile, Token-Kalibrierung, SLO/Goodput & Berichte (#196–#199, #201)

- `EndpointConfig` / `SloConfig` und `llmbench run` unterstuetzen jetzt `--load-mode` (`closed_loop`, `constant_rate`, `poisson`, `trace_replay`), `--arrival-rates`, `--trace-path`, `--tokenizer-path`, `--slo-ttft-ms`, `--slo-tpot-ms`, `--slo-e2e-s`, `--slo-success-rate` und `--seed`.
- `http_bench.one_completion_async` erfasst monotone Request-Zeitstempel (`sent_at`, `first_byte_at`, `first_token_at`, `last_token_at`, `completed_at`, `error_at`, optional `token_times`); `endpoint.py` und `http_bench.py` integrieren `load_scheduler`, `trace_replay` (mit Manifest, Fehlerinjektion und begrenztem Speicher), `request_metrics.summarize` (TTFT/TPOT/E2E P50/P95/P99, SLO, Request-/Token-Goodput, Warmup-Ausschluss) und `token_calibration`.
- HTML-, PDF-, Terminal-Berichte, `endpoint_load.csv` und `compare.py` zeigen Lastprofile, Goodput, Kalibrierungsstatus sowie Generator-Saettigung (`generator_saturated`) und verhindern ein Ranking nicht vergleichbarer oder gesaettigter Endpoint-Laeufe.
- `test_huggingface_adapter_counts_with_a_local_file` mockt `importlib.metadata.version` sauber fuer den `"unknown"`-Fallback bei lokal installiertem `tokenizers`.

### Dokumentation: Apple-Silicon-Bestätigung

- Die Korrekturen aus #145 (Doctor) und #146 (Community-Export), ausgeliefert mit #182, wurden von [enmanuelmag](https://github.com/enmanuelmag) auf echter Hardware getestet und bestätigt (Apple M4 Pro, Metal, llmbench 1.7.1, [Discussion #144](https://github.com/Lautloserspieler/llm-server-benchmark/discussions/144)). Das Wiki (Hardware-Telemetrie) hält fest, was damit belegt ist: Erkennung und Export. GPU-Telemetrie unter Apple Silicon bleibt unverifiziert.

### Setup: Docker-Daemon nur bei Bedarf neu starten

- `setup.sh` (Docker-Modus, Linux) schrieb bei jedem Lauf `/etc/docker/daemon.json` neu und startete den Docker-Daemon neu, auch wenn die NVIDIA-Runtime laengst registriert war. Ohne `live-restore` beendet das laufende Container. Jetzt wird `nvidia-ctk runtime configure` mit anschliessendem Neustart nur ausgefuehrt, wenn `docker info` die Runtime `nvidia` nicht listet.

## 1.7.1 — 2026-12-16

### Archiv-Extraktion ohne Python-3.14-Warnung

- `safe_extract_tar` ruft `tarfile.extract` jetzt mit `filter="data"` auf (zusaetzlich zur eigenen Pruefung; Python 3.14 nutzt ihn ohnehin als Standard). Die `DeprecationWarning` aus der CI mit Python 3.12+ entfaellt. Aeltere Patchstaende ohne den Parameter behalten den bisherigen Aufruf.

### Smoke-Test: Docker-Hinweis und ruhigere Anzeige

- `SMOKE_ALL_BACKENDS` meldet jetzt gleich zu Beginn, wenn Docker nicht erreichbar ist und Ollama/vLLM deshalb uebersprungen werden, statt erst nach dem Modell-Download.
- Der Download des Testmodells schreibt keine tqdm-Zeile pro Aktualisierung mehr in das Terminal; stattdessen erscheint eine Meldung, waehrend die animierte Anzeige die Laufzeit weiterzaehlt.
- `setup.sh`, `START_BENCHMARK.sh` und `SMOKE_ALL_BACKENDS.sh` sind im Repository jetzt ausfuehrbar markiert; ein `chmod +x` nach dem Klonen entfaellt.

### CI mit hash-gepinnten Abhaengigkeiten

- Die CI installiert Entwicklungs-Abhaengigkeiten jetzt aus `requirements-dev.txt` mit `--require-hashes` (universell fuer Python 3.10 bis 3.14 und alle Plattformen aufgeloest) und danach das Projekt mit `--no-deps`. Das beantwortet die Scorecard-Meldungen zu Pinned-Dependencies in den Workflows; Dependabot haelt die Datei aktuell. Setup-Skripte fuer Endnutzer (`setup.sh`, `START_BENCHMARK.sh`) bleiben bewusst unveraendert.

### Code-Scanning aufgeraeumt

- CodeQL-Hinweise ohne Verhaltensaenderung behoben: `wall` im Dauerlasttest wird vorab initialisiert, abstrakte Methoden nutzen `raise NotImplementedError` statt `...`, leere `except`-Bloecke sind kommentiert, doppelte Importe in Tests, Re-Exports in `community/policy.py` per `__all__` und implizite String-Verkettungen im Scorecard-Bericht geklammert.

### llama.cpp auf b12969

- Der gepinnte llama.cpp-Build wechselt von b12230 auf b12969 (2026-12-03). Erst ab diesem Stand kennt llama.cpp den Tokenizer von Qwen4 (`model: qwen4`, #33626). Messwerte mit b12230 sind mit neuen Laeufen nicht direkt vergleichbar; die Build-ID steht im Nachweis der Testbedingungen.

### Fehlerbilder aus dem 5090-Lauf

- Ein Modell, das der llama.cpp-Build nicht versteht (z. B. unbekannter Tokenizer bei Qwen4), wird im GPU-Overload-Modus nicht mehr als Kapazitaetsgrenze gemeldet, sondern als Fehler mit der echten Meldung.
- Source-Builds melden die Release-Nummer (z. B. b12230) statt der Build-Nummer 1 des flachen Klons.
- Die CUDA-Version des Treibers wird zusaetzlich ueber `nvidia-smi -q` gesucht.

### Systemangaben im Nachweis der Testbedingungen

- Der Nachweis der Testbedingungen enthaelt jetzt GPU, Treiber, Compute Capability sowie CUDA-Version (Treiber) und CUDA-Toolkit (nvcc) in Terminal-, HTML- und PDF-Bericht, damit Laeufe auf verschiedenen Systemen vergleichbar sind.

### llama.cpp-Source-Build ohne Web-UI

- Der Source-Build von llama.cpp scheiterte auf dem Server mit "UI: missing required asset(s)", weil die vorgebaute Web-UI aus dem Hugging-Face-Bucket nicht zum Quellstand passte; der Installer fiel danach auf Vulkan zurueck. Der Benchmark nutzt nur die HTTP-API von `llama-server`, deshalb baut der Installer jetzt mit `-DLLAMA_USE_PREBUILT_UI=OFF` ohne eingebettete Web-UI und raeumt halb entpackte UI-Dateien frueherer Laeufe weg.

### Korrekturen nach Serverlauf (RTX 5090)

- Download-Anzeige: Die angezeigte Groesse und Geschwindigkeit war doppelt so hoch (Qwen4 35B-A3B: 65,7 GB statt 32,9 GB). Der Xet-Downloader legt eine zweite Leiste "Reconstructing (incomplete total...)" an, die erst am Ende umbenannt wird; sie wird jetzt von Anfang an ausgeblendet und nicht mehr mitgezaehlt. Der Download selbst war nicht betroffen.
- llama.cpp-CUDA-Build: Liegt nvcc nur unter `/usr/local/cuda/bin` (nicht im PATH), uebergibt der Installer den Compiler jetzt per `-DCMAKE_CUDA_COMPILER`. Bisher scheiterte CMake mit "No CMAKE_CUDA_COMPILER could be found" und der Installer fiel stillschweigend auf Vulkan zurueck.

### Modellkatalog aktualisiert

- Neu im gemeinsamen Katalog (auf llama.cpp, Ollama und vLLM): Gemma 4 E4B (small), Gemma 4 26B-A4B und Granite 4.2 30B (mid), Qwen4 35B-A3B (heavy, GGUF in drei Teilen). Die Ollama-Tags sind explizit auf Q4_K_M festgelegt, damit die Praezision zu llama.cpp passt.
- Hugging-Face-Repositories und GGUF-Dateien aller Katalogeintraege am 2026-12-15 gegen den Hub geprueft; Ollama-Tags der neuen Modelle gegen die Ollama-Bibliothek.
- Bestehende Katalog-IDs und Anzeigenamen bleiben unveraendert, damit alte Ergebnisse vergleichbar bleiben. Die Auswahl "A" (alle Standardmodelle) laedt dadurch ca. 68 GiB mehr.

### Berichtshinweise nach Praxislauf

- VRAM-Ueberlauf wird je Modell gemeldet (Modellgroesse, VRAM, Hinweis auf Shared Memory) und im Ergebnis als `vram_overflow` markiert. Bisher ging der Hinweis beim zweiten Modell verloren, weil der Runner gleichlautende Warnungen ueber Modelle hinweg entfernte.
- Warnung vor fremden GPU-Prozessen ignoriert Overlay-, Tray- und Peripherie-Helfer (z. B. NVIDIA Overlay, Logitech G HUB, AlienFX). Unter Windows fuehrt nvidia-smi sie als GPU-Nutzer, obwohl sie nichts messbar belasten.
- Die Fingerabdruck-Zeile in der Vorpruefung erklaert, dass der Wert von Testdauer und Hardware-Auswahl abhaengt und der Wert im Bericht fuer den tatsaechlichen Lauf gilt.
- Die KV-Cache-Tabelle blendet nicht verfuegbare Felder aus (Terminal und HTML).
- Die Meldung "Soak-Test uebersprungen" erscheint einmal pro Lauf statt je Modell.

### Fortschrittsanzeige und Download-Ausgabe (#209)

- Statuszeile waehrend des Benchmarks neu aufgebaut: `[6/18]`, Gesamtbalken mit Prozent, verstaendliche Phase statt der llama-bench-Rohmeldung (`Messung 9/12 · Durchlauf 1/10`), Laufzeit, Restzeit und Telemetrie. Bei schmalem Terminal entfallen zuerst CPU, Temperatur und Leistung; Restzeit und Balken bleiben. Ohne Unicode-Unterstuetzung wird ein ASCII-Balken verwendet.
- Restzeit genauer: Jeder noch offene Test wird mit der Dauer seiner eigenen Testart gerechnet (bisher wurde die Art des laufenden Tests auf alle offenen angewendet). Juengere Ergebnisse zaehlen staerker, weil spaetere Modelle meist groesser und langsamer sind.
- Strg+C waehrend eines Laufs beendet den llama-bench-Prozess, entfernt die Statuszeile und meldet den Abbruch mit Exit-Code 130 statt eines Stacktraces.
- Modell-Download: pro Modell genau eine Leiste mit Modellname, Prozent, Groesse, Geschwindigkeit und Restzeit. Die doppelten Hilfsleisten von huggingface_hub (`Reconstruction complete`, `Fetching N files`) sind ausgeblendet, die Leiste verschwindet nach dem Modell und ueberlagert die Textzeilen nicht mehr. Pro Modell eine Abschlusszeile mit Groesse, Dauer und Geschwindigkeit, Zaehler `[n/N]` nur fuer wirklich zu ladende Modelle. Ohne Terminal werden nur die Textzeilen ausgegeben. Der Download selbst ist unveraendert; alle neuen Texte sind zweisprachig (DE/EN).

### SGLang: Streaming, Telemetrie und Kontext-Probe (#204)

- `SglangBackend.probe_context` nutzt die generische HTTP-Probe mit Fehlerklassifikation (Kontext ueberschritten, Out-of-Memory, Serverfehler, Verbindung), wie bei vLLM. Streaming (SSE mit Zeit bis zum ersten Token und serverseitigen Tokenzahlen) und die Ressourcen-Telemetrie des Containerprozesses liefert der gemeinsame HTTP-Benchmark-Pfad.
- Neue Tests laufen gegen einen echten lokalen OpenAI-kompatiblen Fake-Server (kein Docker, keine GPU): Streaming-Lauf, Bearer-Header, Serverfehler, Telemetrie mit und ohne PID, Kontext-Probe. `llmbench/backends/sglang.py` steht in `CRITICAL_MODULES`.
- SGLang bleibt eine nicht waehlbare Vorschau ohne gemeldete Faehigkeiten, bis Terminal-UI, Berichte und Hardwarevalidierung (#205) folgen.

### Trace-Replay und Fehlerinjektion (#199)

- Neues Modul `llmbench/trace_replay.py`: spielt JSONL-Traces (`offset_s`, optional `input_tokens`, `output_tokens`, `id`) zu den gespeicherten Zeiten und in gespeicherter Reihenfolge ab. Der Trace wird zeilenweise gelesen; der Speicherbedarf haengt nur von Nebenlaeufigkeit und Warteschlange ab, nicht von der Tracelaenge (Test mit simulierten 100.000 Requests). Das Replay-Manifest (SHA-256, Anzahl, Dauer, Token-Summen) dient als Provenienz.
- Jeder geplante Request endet in genau einem Ergebnis (`completed`, Fehlerart, `cancelled` oder `missed`); `all_accounted` prueft die Summe. Ueberlast des Lastgenerators (verpasste Ankuenfte, Wartezeit auf Client-Slots, verspaeteter Dispatcher) wird als `generator_saturated` markiert und nie als Engine-Fehler gezaehlt; die Abweichung von den gespeicherten Zeiten wird gegen `tolerance_s` (Standard 0,05 s) geprueft.
- Deterministische Fehlerinjektion (`FaultPlan`, Seed Pflicht): HTTP 429/503, Timeout, Abbruch, haengender Stream und abgebrochene Verbindung. `stop` bricht laufende, wartende und noch nicht gestartete Requests ab.
- Noch nicht in Runner, CLI oder Reports eingebunden.

### Deterministischer Lastplaner (#198)

- Neues Modul `llmbench/load_scheduler.py`: Closed-Loop-Nebenlaeufigkeit, konstante Ankunftsrate und Poisson-Ankuenfte mit Pflicht-Seed (`random.Random(seed)`, identischer Plan bei identischem Seed). Der Seed und alle Parameter stehen in der Provenienz. Zeitstempel (`scheduled_at`, `sent_at`, `completed_at`, `error_at`) nutzen die Feldnamen von `request_metrics.RequestTrace`.
- Begrenzte Warteschlange und Nebenlaeufigkeit mit Backpressure; verpasste Ankuenfte werden gemeldet statt verschluckt. Ueberlastung des Lastgenerators (`client_concurrency_limit`, `dispatcher_late`, `arrivals_missed`) wird als `generator_saturated` markiert und nie als Engine-Fehler gezaehlt.
- Noch nicht in Runner, CLI oder Reports eingebunden; Tests laufen deterministisch auf einer virtuellen Uhr.

### SGLang-Backend-Skelett (#203)

- Neues Modul `llmbench/backends/sglang.py` (Vorschau): Container-Lebenszyklus, Modell-Mount, Health-Check und OpenAI-kompatibler Lasttest analog zum vLLM-Backend. Das Image ist per Tag und Digest festgelegt (`lmsysorg/sglang`); Start-Flags stammen aus der SGLang-Dokumentation und sind noch nicht auf Hardware verifiziert.
- `backend setup`/`remove` kennen SGLang intern (Container `llmbench-sglang`, Volume `llmbench-sglang-cache`). Das Backend ist bewusst noch nicht waehlbar (nicht in `SUPPORTED_BACKENDS`/`VALID_BACKENDS`) und meldet keine Faehigkeiten, bis es auf Hardware validiert ist.

### Token-Kalibrierung (#197)

- Neues Modul `llmbench/token_calibration.py`: angeforderte, lokal gezaehlte und vom Server verbrauchte Eingabetokens werden getrennt gespeichert, mit Tokenizer-Quelle/-Version und Status `exact`, `truncated`, `mismatch` oder `unverified` samt maschinenlesbarem Grund. Serverseitiges Kuerzen wird erkannt und nie als verifiziert gemeldet; nicht modellspezifische Zaehler (z. B. der Referenzzaehler) erreichen nie `exact`. Fehlende, fehlerhafte oder zu grosse Eingaben ergeben einen typisierten Status statt erfundener Werte.
- Optionale Adapter ohne neue Pflichtabhaengigkeit und ohne Online-Zugriff: lokales `tokenizer.json` (Extra `pip install -e ".[calibration]"`) und der `/tokenize`-Endpunkt eines laufenden llama.cpp-Servers. Deterministische Fixtures (Englisch, Deutsch, Code, mehrsprachig, Spezialtokens) und `fit_text_to_tokens` fuer Zielgroessen wie 512/4096/8192. Noch nicht in Runner, CLI oder Reports eingebunden.

### Anfrageebene: Latenz, SLO und Goodput (#196)

- Neues Modul `llmbench/request_metrics.py` (nur Berechnung, kein Netzwerk/keine GPU): TTFT, TPOT, ITL und E2E je Anfrage, P50/P95/P99, SLO-Pruefung je Workload sowie Request- und Token-Goodput neben dem Gesamtdurchsatz. Nicht ableitbare Werte sind `None` mit Begruendung (`unavailable`), nie 0. Ist ein konfigurierter Grenzwert nicht pruefbar, gilt die Anfrage als `unverifiable` statt als bestanden. Wiederholungen zaehlen einmal (letzter Versuch), Warmup ist ausgeschlossen. Noch nicht in Runner, CLI oder Reports eingebunden.

### Weitere Commits (Originaltitel)

- fix(archive): tarfile-Extraktion mit filter="data" (Python-3.14-Warnung) (#227) (3c00180)
- fix(smoke): Docker-Hinweis vorab, ruhiger Modell-Download, Start-Skripte ausfuehrbar (#226) (cb7830b)
- ci: install dev dependencies with pinned hashes (#225) (46e46d3)
- chore: CodeQL-Hinweise ohne Verhaltensaenderung aufraeumen (#224) (f4fdcee)
- chore: llama.cpp-Pin auf b12969 (Qwen4-Tokenizer) (#222) (dd4cceb)
- fix: Ladefehler durch unbekannten Tokenizer nicht als Kapazitaet melden, Release-Nummer als Build-ID, CUDA-Version per nvidia-smi -q (#221) (6f335c1)
- feat(report): GPU, Treiber, Compute Capability und CUDA-Versionen im Nachweis der Testbedingungen (#220) (1af61db)
- fix(setup): llama.cpp-Source-Build ohne vorgebaute Web-UI (#219) (f7c6ace)
- fix(setup): doppelt gezaehlte Download-Bytes, nvcc ausserhalb des PATH beim CUDA-Build (#218) (eb00adf)
- feat(models): Modellkatalog aktualisiert (Gemma 4, Granite 4.2 30B, Qwen4 35B-A3B) (#216) (df724c8)
- fix(report): VRAM-Ueberlauf je Modell, weniger Fehlalarme bei GPU-Fremdprozessen, schlankere Hinweise (#215) (41f5dda)
- feat(ui): Statuszeile, Restzeit, Strg+C-Abbruch und Download-Leiste pro Modell (#209) (#214) (773b8f4)
- feat(backends): SGLang Kontext-Probe und Fake-Server-Tests fuer Streaming und Telemetrie (#204) (#213) (785da5c)
- feat(benchmark): Trace-Replay mit Fehlerinjektion und begrenztem Speicher (#199) (#212) (2977ac9)
- feat(benchmark): deterministischer Lastplaner (#198) (#211) (c90433c)
- feat(backends): SGLang-Backend-Skelett als nicht waehlbare Vorschau (#203) (#210) (017a013)
- feat: token calibration records and optional tokenizer adapters (#197) (#208) (684d085)
- feat: add request-level metrics core for latency, SLO and Goodput (#196) (#207) (399fd8e)
- docs: update ROADMAP to released v1.7.0 (#195) (e8ad9ba)
- test: update pinned action SHAs after Dependabot bumps (#194) (f784ad5)
- build(deps): bump actions/setup-python from 5.6.0 to 7.1.0 (#142) (5ccae7f)
- build(deps): bump actions/upload-artifact from 4.6.2 to 7.0.2 (#188) (8825546)
- build(deps): bump the actions-minor-patch group across 1 directory with 6 updates (#187) (719186a)
- chore: propose llama_cpp b12230 reference (#180) (a81f4ad)

## 1.7.0 — 2026-12-14

### Hardware-Nachpruefung und Freigabeumfang

- Nutzerseitig auf maximal vier Stunden begrenzter Test, nach zwei stabilen 15-Minuten-Fenstern ausdruecklich vorzeitig beendet: 31 Minuten 5 Sekunden Last, 3165 erfolgreiche CPU-/CUDA-Anfragen ohne Tokenkuerzungen, je zehn Start-/Stopp-Zyklen und fuenf unabhaengige native CUDA-Referenzmessungen. Alle 22 Testserver entfernt; JSON v2/v3, CSV und DE/EN-HTML/PDF geprueft.
- Bereinigter Nachweis: `docs/validation/2026-12-14-qualification.json`. Kein bestandener Vier- oder Achtstundenlauf; physische Linux-, Ollama/vLLM- und AMD/Intel-Qualifikation wird durch diesen Windows-Lauf nicht erweitert. Telemetrie bleibt gemeinsame GPU-Komponentenmessung einschliesslich Desktop-Aktivitaet, keine Wall-Power- oder getrennte Profilenergie.
- Docker uebernimmt #192: deaktivierte ungepinnte llama.cpp-Web-UI-Downloads beim CUDA-Build.

### Weitere v1.7.0-Korrekturen (#121–#124)

- HTTP-OOM-Stress uebernimmt nur positive ganzzahlige, bestaetigte Tokenzahlen als verifizierte Kapazitaet; `actual_unverified` hat auch bei numerischem Wert Vorrang.
- Telemetrie: AMD-Geraete behalten ihre Plaetze bei geaenderter CLI-Reihenfolge, fehlenden Karten und Timeouts. CompositeProvider ordnet nach Provider und lokaler Geraete-ID zu, reserviert erkannte Geraete vor der ersten Messung und veraendert keine Samples der Unterprovider. Einzelne fehlende NVML-Sensoren loeschen keine anderen Messwerte. NaN/Inf, boolesche und negative Sensorwerte bleiben unverfuegbar; ungueltige Leistungswerte unterbrechen die Energieintegration.
- CLI-Hilfetexte und Beschreibungen werden vollstaendig ueber die DE/EN-Sprachauswahl ausgegeben. CI prueft alle 21 Unterbefehle in beiden Sprachen, auch aus sauberen Windows-/Linux-Wheel-Installationen.
- Soak-Cleanup stoppt den Monitor auch bei Fehler oder Abbruch und versucht das Stoppen beider Server unabhaengig voneinander. Abgebrochene Laeufe sichern `raw_soak.json` mit Status, angeforderter/tatsaechlicher Dauer und Telemetrie; Cleanup-Fehler verhindern einen erfolgreichen Status. Ein Kurztest bleibt kein Achtstunden-Nachweis.

### TGI-Entfernung (#167)

TGI wurde in v1.7.0 gemaess [#167](https://github.com/Lautloserspieler/llm-server-benchmark/issues/167) einschliesslich Legacy-Support entfernt. Als Gruende nennt der Maintainer unzureichende Leistung, Zuverlaessigkeit und Wartbarkeit. Konfigurationen mit `tools.backend: tgi` werden abgewiesen; llama.cpp, vLLM oder Ollama mit passender Modellreferenz und passendem Profil auswaehlen. SGLang-Beta ist fuer v1.8.0 geplant und noch nicht auswaehlbar. Historische TGI-Ergebnisse bleiben lesbar. Bereits geladene Docker-Images und Modell-Volumes bleiben auf der Festplatte; bei Bedarf ausdruecklich mit Docker entfernen.

### Modelle waehrend des Setups herunterladen

- Gemma 3 1B verwendet fuer vLLM jetzt das oeffentlich erreichbare BF16-Repository `unsloth/gemma-3-1b-it` ohne Hugging-Face-Zugangsfreigabe; die Gemma-Lizenz gilt weiterhin.
- `select-models --prepare` laedt jetzt auch die ausgewaehlten vLLM-Modelle direkt in den persistenten Runtime-Cache, mit sichtbarem Fortschritt und Bereinigung des separaten Download-Containers. Fehlgeschlagene Downloads verhindern eine falsche Erfolgsmeldung; bereits geladene Dateien bleiben fuer Wiederholungen erhalten.
- Vorhandene Hugging-Face-Anmeldungen werden fuer Download und vLLM-Start uebernommen, ohne Tokens in Konfiguration oder Kommandozeilen zu schreiben. Geschuetzte Modelle benoetigen weiterhin die Freigabe ihrer Lizenz durch den Nutzer.
- Bootstrap ergaenzt bei Container-Backends keine ungewählten GGUF-Dateien mehr; die explizite Modellauswahl bleibt erhalten.

### Lokale Stabilisierung fuer 1.7.0 (#121–#124)

- HTTP-Kontexttests bestaetigen eine Tiefe nur mit ausreichenden, vom Server gemeldeten Ein- und Ausgabetoken in jeder Wiederholung. Fehlende Tokenzaehler, gescheiterte Wiederholungen und zu kurze Prompts bleiben als nicht verifiziert sichtbar; alte HTTP-Zeilen ohne Nachweis gelten nicht mehr als Kontextbestaetigung. Zeilen speichern die kleinsten beobachteten Tokenzahlen.
- Ollama und vLLM raeumen eigene Container auch bei Ctrl+C waehrend des Profilstarts bzw. bei Fehlern vor Rueckgabe eines Endpoint-Handles auf. Fehlgeschlagener Logabruf verhindert die Bereinigung nicht; Profilstartfehler behalten ihre stabile Kategorie.
- Der OOM-Stresstest akzeptiert explizite 1024-Token-Stufen, misst die gesamte Startphase einschliesslich Modellvorbereitung und behaelt den groessten tatsaechlich verarbeiteten Kontext. Die automatische Kontextstaffel bleibt unveraendert.
- Der Windows-Installer-Test fuer fehlende NVIDIA-Hardware isoliert auch `nvidia-smi`, damit ein realer Treiber auf dem Testrechner das simulierte Szenario nicht umgeht. Neue Regressionstests und lokale Nachweise stehen in `docs/validation/2026-11-29-local.md`; offene Hardware-/Soak-Abnahmen bleiben ausdruecklich getrennt.
- Wiederholte Smoke-Zyklen behalten eigene Serverlogs. Die Portwahl erkennt auch erreichbare Docker-Desktop-/WSL-Weiterleitungen, die eine native Bind-Pruefung allein uebersehen kann. Die Dokumentationspruefung ignoriert generierte Laufzeitumgebungen und Nachweisordner.
- Shellskripte werden auch unter Windows mit LF ausgecheckt, damit sie in Linux/Docker ausfuehrbar bleiben. Ein abgebrochener asynchroner OOM-Serverstart wartet auf seinen Hintergrund-Thread und bereinigt auch spaet erzeugte Handles bzw. fehlgeschlagene Modellvorbereitungen.

### CI-Wartung und manuelle Releases

- Dependabot buendelt Minor-/Patch-Updates. Watcher bieten gezielte Backend-Auswahl und erneute Vorschlaege nach geschlossenen PRs. Action-Pins und Token-Schreibweise sind vereinheitlicht.
- Coverage, CodeQL, Trivy und Scorecard werden als befristete Artefakte gespeichert; publizierte SBOMs werden per Image-Digest exportiert. Geplante Security-Laeufe pruefen alle Kategorien.
- Neuer manueller Release-Workflow mit Dry-Run, synchronisierten Versionsquellen, zweisprachigen Changelogs, Release-PR und explizitem Docker-/Test-Dispatch nach dem Taggen. Anleitung unter `docs/maintenance/release-automation.md`.

### Qualifikations-Preflight fuer 1.7.0

- Neue lesende Vorpruefung `scripts/qualification_preflight.py` fuer llama.cpp, Ollama und vLLM: Werkzeug-/GGUF-Verfuegbarkeit, beobachtete CUDA-Geraete, Docker-Engine, Projekt-Installationszustand und exakte lokale Image-Digests. Es werden keine Backends installiert, Modelle geladen oder Benchmarks gestartet.
- Eindeutige, nicht ueberschriebene Berichtsordner speichern Voraussetzungen und Blocker. Auch ein bereiter Preflight meldet Hardwarequalifikation als `not_run`; CPU-vLLM bleibt ausdruecklich nicht anwendbar. Dokumentation, deutsche/englische Meldungen und Regressionstests ergaenzt; mypy prueft das Skript auf beiden CI-Plattformen.

### Release- und Supportstatus abgeglichen

- README, Roadmap, Architektur-Dokumentation und Wiki fuehren Ollama und Intel-Telemetrie als implementiert, TGI als in v1.7.0 entfernt und SGLang als geplanten Ersatz ohne verfuegbaren Adapter. Historische Phasen sind als solche gekennzeichnet; die CI-Matrix entspricht Python 3.10/3.12/3.14 und mypy auf Linux/Windows mit Python 3.12.
- Das zweisprachige 1.7.0-Qualifikationsprotokoll trennt aktuelle CI-/Testnachweise von historischen Hardwaremessungen, gleicht offene Issues mit #167 ab und benennt die verbleibenden Ollama-, CUDA-/Windows-, Wiederholungs- und Soak-Nachweise. Release-Checklisten und Smoke-Beispiele verwenden ausdruecklich die aktiven Backends; Laufzeitcode und GitHub-Issue-Status bleiben unveraendert.

### Portable Typpruefung und isolierte Entwicklungsumgebung

- mypy wird in der CI zusaetzlich unter Windows geprueft; der bestehende Linux-Checkname bleibt erhalten. Das Dev-Extra enthaelt nun PyYAML-Typdefinitionen.
- Linux-Affinitaets- und Windows-Admin-APIs werden dynamisch aufgeloest. Explizite Pruefungen optionaler Timeout-, Thread- und Concurrency-Werte erhalten die bisherigen Fallbacks ohne Typausnahmen.
- CONTRIBUTING dokumentiert direkte Aufrufe mit dem isolierten Windows-Interpreter sowie einen Abhaengigkeitscheck. Regressionstests pruefen fehlende Plattform-APIs und leere numerische Overrides.

### Lokale Stabilisierung: Community-Export, Doctor und Update-Watcher

- Community-Export (#146): llama.cpp-Build-Commits und begrenzte Runtime-Entwicklungsversionen bleiben mit ihrer Provenienz erhalten. Fingerabdruecke werden aus denselben normalisierten Einstellungstypen erzeugt und geprueft; Integer-Werte wie `delay_seconds: 0` blockieren den Export nicht mehr. Bereits gueltige Exporte bleiben kompatibel; zuvor ungueltige muessen aus der Summary neu erzeugt werden.
- Doctor (#145): Eine leere NVIDIA-/AMD-/Intel-Geraeteliste wird nicht mehr als CPU-only-Ausfuehrung ausgegeben. Erkannte Apple-Silicon-Unified-Memory-Domaenen werden mit Quelle genannt, ohne effektives GPU-Offloading oder dedizierten VRAM zu behaupten. Neue Meldungen sind deutsch/englisch verfuegbar.
- Ollama-Update-Watcher: Gemeinsame Versionskonstanten in Tests und Dokumentation sind erlaubt; nur die verbindlichen Backend-Defaults muessen die alte Referenz enthalten. Vor dem Schreiben werden alle Pflichtreferenzen geprueft; andere Versionen und laengere Tags bleiben unveraendert.

### Kein stilles Vulkan statt CUDA

- Der Block „Nachweis der Testbedingungen“ zeigt die GPU-API (`cuda`, `vulkan`, ...), die llama.cpp laut `--list-devices` wirklich nutzt. Bei einer NVIDIA-GPU mit Vulkan-/CPU-Build warnt der Lauf (Vulkan ist dort erfahrungsgemaess deutlich langsamer) und speichert die Warnung im Ergebnis.
- Wer CUDA anfordert, bekommt bei einem Vulkan-/CPU-Build einen Fehler vor der Messung statt einer Vulkan-Messung. Neu: `llmbench install-llama-cpp --backend auto|cuda|vulkan|cpu`; der Installer speichert den angeforderten neben dem installierten Build-Typ und meldet nach der Installation deutlich, was laeuft.
- Der Backend-Smoke-Test zeigt die GPU-API (z. B. `GPU (cuda)`) und bricht bei angefordertem CUDA ohne CUDA-Geraet ab.

### v1.7.0-Qualitaetsgates (Issues #120 bis #123)

- Typpruefung: die mypy-Ausnahmeliste ist vollstaendig entfernt (alle 71 Module werden geprueft), ebenso die Ruff-Ausnahmen je Datei. Der Coverage-Gate steigt von 45 % auf 75 % (gemessen: 81 %, mit Branch-Coverage); kritische Rechen-/Probe-Module muessen mindestens 85 % Branch-Coverage erreichen (`scripts/check_module_coverage.py`). Neuer Windows-CLI-Smoke mit sauberer Wheel-Installation.
- Backend-Installationszustand wird atomar geschrieben; ein unterbrochener Pull hinterlaesst keinen halben Zustand. Fehlgeschlagene Asset-Downloads (Netzwerk/Proxy) melden jetzt einen verstaendlichen Fehler mit Proxy-Hinweis und entfernen Teildateien.
- Telemetrie: der AMD-Provider erfindet keine Nullwerte mehr fuer fehlende Sensoren. Faellt ein Hersteller-Provider in einer Messrunde aus, behalten die Geraete der anderen Hersteller ihre Position. Ergebnisse enthalten `units`, `sampling` (Intervall, Jitter, Sampler-Overhead) und `sample_completeness` je GPU. Leistungsintegration ueberbrueckt keine Luecken von mehr als zehn Messintervallen (mindestens 10 s).
- Smoke-Test: `--cycles N` wiederholt Start/Stopp je Backend. Neues Qualifikationsprotokoll `docs/validation/v1.7.0-qualification.md`: es trennt, was die Testsuite belegt, von den Nachweisen, die echte Hardware brauchen. Auf einer RTX 5070 unter Linux sind die Start/Stopp-Zyklen (Ollama, vLLM, llama.cpp), die NVIDIA-Telemetrie, der Ollama-Kontexttest und der llama.cpp-Soak belegt; die aktuell offenen Hardware- und Soak-Nachweise sind im Qualifikationsprotokoll aufgefuehrt.
- Der Soak-Test wird fuer Backends ohne `multi_model` (Ollama, vLLM) mit klarer Meldung uebersprungen und nicht mehr mitgezaehlt, statt mit „llama-server wurde nicht bereit“ zu scheitern. Auf einer RTX 5070 scheiterte der Soak mit Ollama, mit llama.cpp lief er.
- Tests: Ollama-Kontextstufen 1024/4096/8192 (exakter, unzureichender und gekuerzter Verbrauch), Fehlerpfade fuer fehlendes Docker, fehlende NVIDIA-Runtime, CPU-only Ollama, Proxy-/Download-Fehler und unterbrochenes Setup.

### Sicherheits-Hardening fuer v1.7.0

- TAR-/ZIP-Archive werden vor dem Entpacken validiert; Staging schuetzt bestehende Installationen bei abgelehnten Archiven.
- Zugangsdaten werden in oeffentlichen Konfigurationen, JSON-Dateien, Kommandozeilen und exportierten Logs maskiert, auch in Argumentlisten und zitierten Authorization-Headern. Konfigurationen werden atomar geschrieben.
- Release-Watch-Jobs trennen Lese- und Schreibrechte; Actions und Standard-Images sind auf Commit-SHAs bzw. Digests gepinnt. Wiki-Publishing behaelt seine temporaere Authentifizierung bis zum Push.
- Lokale Docker-Builds verwenden einen separaten Build-Tag und speichern das ausgewaehlte Image fuer spaetere Starts. Installer-Downloads und Sicherheitsregressionstests wurden erweitert.
- Hardening-Dokumentation beschreibt manuelle Repository-Regeln und noch erforderliche Hardware-/Runner-Abnahmen.


### Automatischer GPU-Smoke-Test fuer alle Backends

- Der Starter installiert fehlende Backends, bevorzugt verfuegbare GPUs und zeigt Fortschritt, Phasenlaufzeiten sowie eine kompakte Ergebnisuebersicht. CPU-Modus, strenge Auswertung und Installation lassen sich explizit steuern.
- Isolierte Smoke-Container, automatische Portauswahl, sofortige Absturzerkennung, gesicherte Logs und atomare Teilberichte verbessern Fehlerbehandlung und Abbruch/Cleanup.
- Kleine vLLM-Smoke-Profile begrenzen Speicher und Warmup. Normale Benchmarkprofile bleiben unveraendert. OpenAI-Requests uebertragen den konfigurierten Modellnamen.
- Praxistest auf einer RTX 5070: llama.cpp, Ollama und vLLM haben gemeinsam Start, Health-Check, Generierung und Cleanup bestanden. Regressionstests und deutsche/englische Dokumentation erweitert.
- AMD-Telemetrie ignoriert gueltiges JSON ohne Objektstruktur, statt beim Einlesen fehlerhafter CLI-Ausgaben abzustuerzen.


- Ollama-Kontextprobe: `truncate: false` und `shift: false` verhindern stille Prompt-Kuerzung auf aktuellen Servern. Im GPU-Praxistest mit Ollama 0.40.9 wurden sonst 4.173 Eingabe-Tokens bei `num_ctx=1024` auf 514 gekuerzt und faelschlich als bestanden gemeldet.

### Review-Korrekturen (Stress, Probe, Telemetrie, Datasets)

- OOM-Stresstest: schlägt `start_server` nach `docker run` fehl, wird der Container jetzt aufgeräumt; `failure_category` entfällt bei Erfolg; `startup_failed`/`probe_error` sind Konstanten.
- HTTP-Probe: `oom` nur noch als Wort bzw. `oom-kill`/`OOMKilled` (nicht in `bloom`/`room`), generische `CUDA error` zählen nicht mehr als OOM, HTTP 404 mit Modell-Marker wird vor der OOM-Prüfung klassifiziert. Fehlende Token-Zahlen werden als `actual_unverified` markiert und nie als `max_stable_prompt_tokens` gewertet (llama.cpp-Altverhalten unverändert); die Ollama-Truncation-Prüfung scheitert nicht mehr an Tokenizer-Abweichungen über 512 Tokens.
- Intel/NVIDIA-Telemetrie: ein ausgefallenes Device behält seine Position (alle Werte `null`) statt übersprungen zu werden; Intel nutzt nur die Core-Temperatur und ein 3-s-Timeout für `xpu-smi`.
- Dataset-Manifest: Gesamt-Hash über `files[]` wird geprüft, `reference()` trägt `verified`; strengere Pfadprüfung (NUL, `:`, reservierte Windows-Namen); `infer_task_view` ignoriert Nicht-Dict-Elemente.
- Modellreferenzen: gemeinsame Regel für `runner._model_meta` und Stresstests; relative lokale Pfade werden gegen das Konfigurationsverzeichnis statt gegen das CWD geprüft.
- Lokale Review-Pruefung: HTTP-Probes verwerfen fehlende/unvollstaendige Generierungen und ungueltige Tokenzahlen; Dataset-Manifeste mit Windows-Pfadtrennern werden auch unter Linux verifiziert. Ruff- und mypy-Fehler korrigiert.

### Intel-GPU-Telemetrie (Phase E)

- Neuer `IntelProvider` liest Auslastung, VRAM, Temperatur und Leistungsaufnahme über `xpu-smi` (Erkennung per `xpu-smi discovery -j`, ein `xpu-smi stats -d <id> -j`-Aufruf pro GPU). Nicht gelieferte Werte bleiben leer (`null`) statt `0`; `compute_pids` bleibt leer. Der `CompositeProvider` kombiniert Intel bei Bedarf mit NVIDIA/AMD; Telemetriequelle `xpu_smi`.

### Multimodal Groundwork (additiv, Textpfad unverändert)

- Neues Paket `llmbench/tasks/`: `TaskAdapter`/`RuntimeAdapter`, `TaskId`-Enum, Workload-Registry und `TextGenerationTask` als dünne Beschreibung des bestehenden Textpfads (`runner.py` unverändert).
- Dataset-Manifest (`DatasetManifest`, `load_dataset_manifest`) mit Quelle, Version, Lizenz, SHA-256 und Sample-Auswahl sowie Fehlerklassen und Hash-Prüfung.
- Schema v3 akzeptiert optionale Felder `task`, `workload` und `dataset`; ältere v3-Resultate ohne diese Felder bleiben unverändert lesbar. Kein universeller Score, fehlende Werte werden nie als 0 gespeichert.
- Architekturdokumente (`docs/architecture/`) und Roadmap aktualisiert.

### Stresstests für vLLM und Ollama

- Neuer generischer HTTP-Kontext-/OOM-Probe (`llmbench/backends/http_probe.py`): vLLM, TGI und
  Ollama deklarieren `oom_probe` jetzt wahrheitsgemäß als unterstützt. Fehlschläge erhalten eine
  `failure_category` (`out_of_memory`, `context_exceeded`, `context_truncated`, `timeout`,
  `connection_error`, ...). Ollama-Prompts, die still auf `num_ctx` gekürzt wurden, zählen nicht als bestanden.
- OOM-Stresstest: Server-Start läuft in einem Worker-Thread (behebt den Fehler "event loop is already
  running" bei Ollama), ein fehlschlagender Probe erzeugt weiterhin ein `oom.json`, und Runtime-Modellreferenzen
  (`llama3.2:3b`, `org/model`) werden nicht mehr zu Dateipfaden aufgelöst (auch im TTFT-Stresstest).
- `quantization` und `multi_model` bleiben für diese Backends unsupported (`backend_capability_missing`, Exitcode 2);
  Begründung in `docs/architecture/backends.md`.
- Tests gegen einen lokalen Fake-HTTP-Server (`tests/test_http_probe.py`): vLLM-/Ollama-Antworten, OOM-,
  Validierungs-, Timeout-, Verbindungsabbruch-, Abbruch- und Cleanup-Fälle sowie vLLM-Health und Start/Stopp.
  Noch nicht gegen echte GPU-/Docker-Läufe validiert.

### Weitere Commits (Originaltitel)

- fix: stabilize v1.7 model setup and context qualification (3539ddf)
- ci: streamline workflows and add reviewed manual release automation (#186) (5e82f86)
- feat: offer the same models on every backend (shared model catalog) (#175) (a547984)
- feat: add read-only hardware qualification preflight (#185) (cc38cb0)
- docs: reconcile backend support and v1.7 release readiness (#184) (f7dd888)
- fix: make type checks portable across Windows and Linux (#183) (58a3230)
- fix: stabilize community exports, Apple diagnostics and Ollama updates (#182) (3861145)
- feat: never run Vulkan silently instead of CUDA on NVIDIA (#174) (d53d101)
- docs: record that TGI is being discontinued (#167) (#173) (30b8337)
- feat: v1.7.0 quality gates, probe/telemetry hardening, qualification protocol (#172) (439097a)
- ci(security): migrate pinned CodeQL Action v3 to v4.39.2 (#171) (ca593cc)
- ci(security): make OpenSSF Scorecard findings actionable (#170) (69ee26d)
- fix: harden security for v1.7.0 (#168) (8afe717)
- feat: automate GPU backend smoke tests with progress and safe startup (#166) (09f8f57)
- feat: automatically download Gemma 3 1B for llama.cpp smoke test (#164) (79035c6)
- fix: prepare smoke test dependencies and skip missing GGUF (#163) (876912a)
- docs: start Linux backend smoke check with bash (#162) (e9a57ba)
- feat: one-command smoke test for all backends (#161) (0d11282)
- chore: propose vllm v0.32.0 reference (#159) (6ec185e)
- chore: propose llama_cpp b12052 reference (#160) (db6c4fa)
- fix: detect llama.cpp numbered builds in release watch (#157) (c7f36e5)
- feat: weekly release watch for llama.cpp, vLLM and TGI (#156) (181bbaf)
- feat: select TTFT concurrency levels before stress run (#155) (c5d2ef6)
- fix: keep CPU/GPU selection in Ollama stress tests (#154) (0e7d3f8)
- chore: propose Ollama 0.40.13 reference (#153) (9c50286)
- Improve readability of Ollama release review PRs (#152) (f538aa0)
- Automate weekly Ollama release review (#150) (4823984)
- Pin the Ollama reference image and document updates (#121) (#149) (fd9e72a)
- fix: distinguish HTTP validation errors from context failures (#121) (#148) (21659ec)
- fix: avoid verifying ambiguous Ollama context probes (#121) (#147) (e67c472)
- chore: introduce versioned GitHub issue label palette (#141) (b7df22d)
- feat: Intel telemetry, HTTP stress probes and multimodal groundwork (#115) (f1d37cf)
- chore(release): prepare 1.6.5 with stable Ollama backend (#114) (7fa0412)
- fix: Docker pull progress, llama.cpp release pin and public report defaults (#113) (5089d7c)
- fix(windows): allow Ollama with CPU-only Docker and honor saved setup (#112) (249a88d)
- docs: mark TGI and Ollama as Beta pending extensive testing (#111) (57eadac)
- Ollama-Berichte: Serverzeiten, Prefill/Decode, ruhigere Prozesswarnung, PDF-Layout (#110) (6a70da4)
- Fix: Ollama-Messung sendet Modellname und Optionen, bessere Diagnose (#109) (ac6c23b)
- Fix: Ollama-Modellreferenzen nicht mehr zu Dateipfaden umschreiben (#108) (c802e8c)
- feat: download selected Ollama models during setup (#107) (84ca20d)
- ci: skip Docker image build for Python-only PRs (#106) (43accea)
- feat: add curated Ollama model selection (#105) (1253fd9)
- fix: simplify setup and choose backend before runtime install (#104) (2112e80)
- fix: select backend before backend-specific models (#103) (a1ce720)
- fix: expose backend selection in setup and benchmark launchers (#102) (1fe00d6)
- feat: Phase 3 Ollama backend integration (#101) (05d8b7e)
- feat: Phase 2 TGI backend integration (#100) (6d201b5)
- feat: Phase 1 backend capabilities and stress decoupling (#99) (c083f8c)
- docs: define Phase 0 architecture contracts (#98) (3f97e44)

## 1.6.5

Ollama ist jetzt ein stabiles Backend (CPU und GPU). TGI wird als Beta ausgeliefert und soll in 1.7.0 stabil werden.

### Setup- und Reporting-Fixes (AMD-/Windows-Praxistest)

- Docker-Image-Downloads und das Entpacken der Layer für Ollama, TGI und vLLM werden jetzt live im Terminal angezeigt.
- llama.cpp auf `b11748` fixiert; bereits installierte Builds mit einer abweichenden hinterlegten Version werden unter Windows und Linux nicht mehr stillschweigend wiederverwendet.
- Firmeninterne Projektbezeichnung aus Beispielkonfiguration und Bootstrap-Standard entfernt. Der überflüssige Standard-Projektname entfällt in Terminal-, HTML- und PDF-Berichten; benutzerdefinierte Projektnamen bleiben sichtbar.


### Backend-Auswahl in Setup und Benchmarkstart

- `setup.bat` / `setup.sh` führen im Standardmodus die Host-Orchestrierung weiter und bieten
  Ollama, TGI und vLLM nach der Docker-Einrichtung zur Installation und Auswahl an.
- `START_BENCHMARK.bat` / `START_BENCHMARK.sh` zeigen vor dem Lauf die bereits installierten
  Backends an; `--choose-only` verhindert dabei neue Downloads.
- Der komplette llmbench-Docker-Container wird nur noch im expliziten
  `LLMBENCH_EXECUTION_MODE=docker` verwendet. Im Standardmodus `auto` startet llmbench die
  Backend-Container vom Host aus, damit Ollama/TGI/vLLM funktionieren.


### TGI-Backend (Phase C)

- Neues Backend `tgi`: `TgiBackend` startet `ghcr.io/huggingface/text-generation-inference`
  als Docker-Container und misst Prompt Processing, Text Generation und Long Context über
  die OpenAI-kompatible `/v1/completions`-Schnittstelle.
- `TgiBackend` ist in der Backend-Factory (`llmbench/backends/__init__.py`), der Projektkonfiguration
  (`tools.backend: tgi`, `tools.tgi_image`), dem Setup-Image-Katalog und dem Runner neben
  `VllmBackend` registriert.
- Unterstützt die Basiscapabilities `endpoint`, `streaming`, `concurrency` und `long_context`.
  KV-Cache-Beobachtung, OOM-Probe und lokaler Quantisierungsvergleich sind für TGI noch nicht
  implementiert.
- Tests und Dokumentation (`docs/architecture/backends.md`, `docs/architecture/backends.en.md`,
  `ROADMAP.md`, `ROADMAP.en.md`) ergänzt.


### Ollama-Backend (Phase 3)

- Neues Backend `ollama`: `OllamaBackend` startet `ollama/ollama` als Docker-Container
  und benchmarkt über die native `/api/generate`-API.
- Vorhandene Ollama-Modellnamen werden aus dem persistenten `/root/.ollama`-Volume
  weiterverwendet; fehlende Library-Modelle werden vor dem Benchmark automatisch geladen.
- Lokale GGUFs werden über Ollamas aktuelle Blob/Create-API importiert. Gesplittete GGUF-Sätze
  werden geprüft und Shard für Shard hochgeladen; Importfehler werden nicht mehr unterdrückt.
- `profile.ollama_num_ctx` und `profile.ollama_num_gpu` werden an die native Anfrage
  weitergegeben. CPU-Profile fordern keinen NVIDIA-Container-Runtime-Zugriff an.
- Prompt-, Generation-, Long-Context-, Endpoint-Load- und Quality-Gate-Pfade verwenden
  gemeinsam den Dialekt `ollama_native`; Benchmark-Prompts laufen roh ohne Template-Umschreibung.
- Community-Export, Setup/Install/Remove, Tests und Backend-Dokumentation enthalten Ollama nun
  zusätzlich zu llama.cpp, vLLM und TGI.

## 1.6.0

### Phase 1: Backend-Capabilities und Stresstest-Entkopplung

- Neue unveränderliche `BackendCapabilities` beschreiben optionale Adapter-Fähigkeiten wie
  Endpoint, Concurrency, Long Context, KV-Cache-Beobachtung, OOM-Probe,
  Quantisierungsvergleich und Multi-Model-Betrieb.
- TTFT-, OOM-, Quantisierungs- und Multi-Tenant-Stresstests verwenden jetzt die zentrale
  Backend-Factory statt `LlamaCppBackend` bzw. `run_llama_bench` direkt aufzurufen.
- Nicht unterstützte Stress-Workloads werden als `skipped` mit
  `reason: backend_capability_missing`, benötigten/fehlenden Capabilities und Exitcode 2
  dokumentiert statt als Fehler zu erscheinen.
- Der TTFT-/Concurrency-Stresstest kann damit auch über den vorhandenen vLLM-Adapter laufen.
  OOM-Probe, lokaler Quantisierungsvergleich und Multi-Model-Stress bleiben für vLLM bis zu
  einer belastbaren Implementierung explizit deaktiviert.
- Die llama.cpp-spezifische Kontextprobe über `/tokenize` und `/completion` liegt jetzt
  im Backend und nicht mehr im generischen OOM-Stressmodul.
- Regressionstests prüfen die Capability-Matrix, strukturierte Unsupported-Skips und den
  backend-unabhängigen TTFT-Pfad.

### Community-Export: lokaler, datenschutzbewusster Austausch

- Neuer Befehl `llmbench community-export` erzeugt lokal geprüfte, bereinigte JSON-Artefakte aus bestehenden Benchmark-Zusammenfassungen; es erfolgt kein automatischer Upload.
- `community-export --preview` zeigt den exakten Export vor dem Schreiben. `community-validate` prüft die veröffentlichten Ergebnisse offline gegen das mitgelieferte Schema.
- Optionale Nicknames, selektierbare Hardware-/Energiedaten, Modellidentität, sichere Fehlerbehandlung und isolierte Stapelverarbeitung erleichtern den späteren Austausch in der Community.


### Vergleich: echte Energieeffizienz

- `llmbench compare` verwendet fuer das Effizienz-Ranking jetzt die gespeicherten
  `tokens_per_joule`- und `wh_per_1k_tokens`-Werte aus der System-Telemetrie statt
  eines neu berechneten GPU-only-Tokens/s-pro-Watt-Werts.
- Der Vergleich bewahrt Messumfang und Komponentenabdeckung. Unterschiedliche Energie-
  Scopes werden als nicht vergleichbar markiert und nicht im Effizienzscore gerankt.
- Alte GPU-only-Tokens/s/W-Werte bleiben fuer bestehende Ergebnisdateien informativ
  sichtbar, beeinflussen den Gesamtscore aber nicht mehr.
- HTML, PDF, `comparison.json` und die neue `comparison_efficiency.csv` enthalten
  Tokens/Joule, Wh/1k Tokens und gemessene Komponentenenergie, soweit vorhanden.

### System-Telemetrie: Reporting abgeschlossen

- Terminal-, HTML- und PDF-Berichte zeigen jetzt CPU-Auslastung, Frequenz, Temperatur,
  Paketleistung und CPU-Energie sowie GPU-Leistung, Temperatur und Energie.
- Gemessene CPU-/GPU-Komponenten werden als `measured_components` mit Messumfang,
  Durchschnitts-/Spitzenleistung und Energie dargestellt und nie als Wall-Power ausgegeben.
- Prompt- und Generationstests zeigen, soweit berechenbar, Tokens/Joule und Wh/1k Tokens;
  fehlende Sensorwerte erscheinen als nicht verfuegbar statt als 0.

### Effektive KV-Cache-Introspektion

- Schema-v3-Ergebnisse speichern jetzt pro Benchmark-Profil eine herkunftsbehaftete,
  effektive KV-Cache-Konfiguration. Angeforderte Einstellungen bleiben davon getrennt.
- llama.cpp und vLLM erfassen nur explizite Runtime-/Log-/Metrikbeobachtungen;
  fehlende oder widerspruechliche Werte bleiben sichtbar als unknown/unavailable und
  lassen einen ansonsten gueltigen Benchmark nicht fehlschlagen.
- Terminal, HTML, PDF und CSV zeigen den vergleichbaren KV-Cache-Kern; spezifische
  Backend-Details bleiben im JSON-Artefakt.
- llama.cpp verwendet `build_commit` als gemeinsame Runtime-Version und bewahrt
  `build_number` als natives Detail. vLLM speichert native Cache-Tokenzahl und
  executor-weites GPU-Speicherbudget nur als Details, nicht als vergleichbare
  KV-Kapazität oder KV-Speichernutzung; Gesamt-VRAM-Telemetrie bleibt unverändert.

### System-Telemetrie: Energie und Effizienz

- CPU-Energie nutzt vorhandene RAPL-/Powercap-Energiezaehler direkt, wenn sie
  verfuegbar sind; GPU-Energie wird aus gemessener Leistung und realen
  Sample-Zeitstempeln integriert.
- CPU- und GPU-Energie werden als `measured_components` zusammengefasst.
  Diese Werte werden ausdruecklich nicht als Netz-/Wall-Power bezeichnet.
- Prompt- und Generation-Benchmarks koennen konservative Effizienzwerte wie
  Tokens/Joule und Wh/1k Tokens ausgeben, wenn Energie und Arbeitsmenge
  eindeutig bestimmt sind. Long-Context bleibt vorerst ohne Effizienzclaim.
- Schema v3 speichert Herkunft und Messumfang der neuen Energie- und
  Effizienzwerte; fehlende Sensoren bleiben unavailable statt als 0 zu erscheinen.

### Memory-Bandwidth-Charakterisierung

- Schema-v3-Hardwareartefakte stellen Memory-Domains getrennt von GPUs mit
  expliziter GB/s-Herkunft sowie Unknown-/Unavailable-Zustaenden dar.
- Apple Silicon kann einen kleinen gebuendelten Katalog offizieller Spezifikationen
  matchen; NVIDIA bewahrt sichere NVML-Bus-/Clock-Eingaben ohne geratene
  Data-Rate-Formel, und AMD-SMI-Werte sind als Current-Clock-Provider-Operating-Ceilings markiert.
- `llmbench run --collect-memory-bandwidth` zeichnet optional einen installierten
  Apple-System-DRAM-Trace von `mactop` auf. Die Beobachtung ist experimentell,
  nicht blockierend und nie prozessexklusive effective bandwidth.
- Danke an @enmanuelmag fuer Roadmap und Design-Review.

### Ergebnisschema v3: Herkunft

- Neue Ergebnisartefakte verwenden Schema-Version 3 und speichern Nachweise für angeforderte,
  voreingestellte, erkannte, berechnete, gemessene und verifizierte Werte. Die erste Migration
  umfasst konfigurierte GPU-Layer, erkannte physische CPU-Kerne und gemessenen llama.cpp-Durchsatz.
- Leser, Berichte, Vergleich und CSV-Export bleiben mit Schema-v2-Ergebnissen kompatibel.
  HTML/PDF enthalten einen kompakten Herkunftsabschnitt; CSV erhält skalare Herkunftsspalten.
- Danke an @enmanuelmag für Roadmap und Review-Richtung.

### Verifizierte Kontext-Kapazitaet und Tiefenkurve

- Long-Context-Ergebnisse leiten pro Profil ein `maximum_verified_context` nur aus Tiefen ab,
  bei denen Prompt Processing und Text Generation beide vollstaendig abgeschlossen wurden.
- Schema v3 speichert dieses Maximum mit `source: verified`, Einheit `tokens` und
  `experimental_validation` als Nachweis.
- Die normalisierte Kapazitaetsstruktur bewahrt angeforderte/abgeschlossene Tiefen, die erste
  fehlgeschlagene Tiefe, OOM-/Kapazitaetsgrenzen getrennt von Timeouts sowie die verfuegbare
  Prefill-/Decode-Kurve.
- HTML-, PDF- und Terminal-Berichte zeigen das verifizierte Maximum und die Kontexttiefen-Tabelle.

### Ubuntu-Referenzlauf: CPU-Isolation, Kapazitaetsstatus und Long-Context-Recovery

- CPU-only llama.cpp-Profile erzwingen jetzt neben `gpu_layers: 0` auch
  `device none`. Aktuelle Builds bekommen zusaetzlich deaktivierten
  Operation-Offload, damit CUDA-Builds Prompt-Operationen nicht mehr
  unbemerkt auf die GPU auslagern.
- Erwartete VRAM-Grenzen beim kombinierten Soak-Test werden als
  `skipped_capacity` statt als allgemeiner Fehler gespeichert. Das gilt
  insbesondere fuer Full-GPU-Profile, deren Gewichte bereits im Preflight
  nicht in den erkannten VRAM passen.
- Bricht ein Long-Context-Lauf erst an einer spaeten Kontextstufe ab, bleiben
  alle zuvor vollstaendig abgeschlossenen Prompt-/Generationspaare erhalten.
  Der Lauf wird als `partial` gespeichert und dokumentiert die nicht erreichte
  Kontextstufe sowie eine erkannte Kapazitaetsgrenze.
- Das gilt jetzt auch bei einem **Benchmark-Timeout**: vollstaendige Kontextstufen
  aus dem bereits geschriebenen llama-bench-JSON werden gerettet, waehrend eine
  nur halb abgeschlossene naechste Stufe verworfen wird. Der Grenzgrund bleibt
  als `limit_status: timeout` sichtbar.
- Die OOM-/Kontext-Stressleiter reicht im Standard jetzt bis 393216 Tokens
  (384K). Alte, unveraenderte Standardlisten bis 130K werden automatisch auf
  die neue Leiter migriert; explizit angepasste Benutzerlisten bleiben
  unangetastet.
- Fehlen fuer den Quantisierungs-Stresstest zwei Quantisierungen desselben
  Basismodells, wird der Test jetzt als `skipped` (Exitcode 2) statt als
  Fehler behandelt und schreibt trotzdem eine strukturierte `quant.json`
  mit dem Grund. Die normale Referenzsuite wird dadurch nicht mehr
  faelschlich als teilweise fehlgeschlagener Stresslauf markiert.
- Terminal-, HTML-, PDF-, CSV- und Vergleichsausgaben verstehen die neuen
  Teil-/Kapazitaetsstatus und zeigen valide Teilergebnisse weiterhin an.
- Regressionstests bilden die im Ubuntu/RTX-5090-Referenzlauf beobachteten
  Faelle nach: CPU-Prompt-Offload trotz `-ngl 0`, VRAM-Limit im Soak-Test
  sowie Qwen3.8-27B mit erfolgreichen Messungen bis 131K und Abbruch bei 262K.
- Docker-CI erzwingt fuer den Runtime-Security-Layer einen taeglich wechselnden
  Cache-Key. Dadurch wird `apt-get upgrade` nicht mehr aus einem veralteten
  BuildKit-Cache wiederverwendet, wenn Ubuntu inzwischen Security-Updates
  bereitstellt; der teure llama.cpp-CUDA-Build bleibt weiterhin cachebar.

### GitHub Wiki als zweisprachiges Benutzerhandbuch

- Die versionierten Wiki-Quellen liegen jetzt getrennt unter `wiki/de/` und
  `wiki/en/`; alle Benutzerseiten sind vollstaendig auf Deutsch und Englisch
  vorhanden.
- `Home.md` dient als Sprachwahl. Jede Seite besitzt einen direkten Wechsel
  zwischen der deutschen und englischen Gegenstelle.
- `_Sidebar.md` und `_Footer.md` bieten Navigation fuer beide Sprachen.
- Der Workflow `Publish Wiki` prueft, dass jede DE-Seite eine EN-Gegenstelle
  besitzt, und veroeffentlicht die Quellen als flache `DE-*`- und `EN-*`-
  Seiten in die GitHub-Wiki.
- Ein noch komplett leeres Wiki wird absichtlich nur mit einem Hinweis
  quittiert; nach der einmaligen Home-Seite kann der Workflow manuell gestartet
  werden und synchronisiert danach automatisch bei Wiki-Aenderungen.
- Die README verlinkt die Wiki als zweisprachiges Benutzerhandbuch.


### Hugging-Face-Download erkennt fertige GGUFs korrekt

- Fix: Die Rich-tqdm-Bridge implementiert nun `set_description_str`, das aktuelle
  `huggingface_hub` nach abgeschlossenen Xet-Downloads aufruft.
- Ein bereits vollstaendig lokal vorhandenes GGUF wird nach einem spaeten
  Progress-/Abschlussfehler erneut erkannt und nicht mehr faelschlich als
  fehlgeschlagener Download gewertet.
- Regressionstests bilden den beobachteten Fall nach: Datei fertig geschrieben,
  anschliessend Progress-Callback-Fehler.


### Standard-Modellsuite auf 2026 aktualisiert

- Die Setup-Terminal-UI zeigt jetzt auch DeepSeek-V4-Flash-0731 als
  `[EXTREME]` an. Es kann gezielt ueber seine Modellnummer ausgewaehlt werden;
  `A = Alle Standardmodelle` bleibt bewusst auf die sechs normalen
  Referenzmodelle begrenzt und startet keinen Extreme-Download.
- Quick Start, Installation und Modell-Suite in der DE/EN-Wiki beschreiben den
  normalen Ablauf jetzt korrekt ueber `START_BENCHMARK.bat` bzw.
  `START_BENCHMARK.sh` und die Terminal-UI fuer Dauer, Hardware und
  zusaetzliche Stresstests. Direkte CLI-Befehle sind als fortgeschrittene
  Nutzung eingeordnet.
- Ersetzt die alte Referenzsuite durch aktuelle Modelle: Qwen3.5-9B,
  Gemma-4-12B-IT, Qwen3.8-27B, GLM-4.7-Flash,
  Qwen3.5-122B-A10B und Mistral-Small-4-119B-2603.
- GLM-4.7-Flash ersetzt Qwen3.5-35B-A3B im Mid-Slot, damit die Standardsuite
  nicht zu stark auf einer einzigen Modellfamilie basiert. Alte gespeicherte
  Auswahlen werden automatisch von Qwen3.5-35B-A3B auf GLM-4.7-Flash migriert.
- DeepSeek-V4-Flash-0731 ist als separate `extreme`-Suite verfuegbar und
  absichtlich nicht Teil von `all`, damit Setup nicht ungefragt ein
  ca. 145-GiB-Modell herunterlaedt.
- Verwendet die jeweils vorhandene 4-Bit-Referenzquantisierung:
  Q4_K_M fuer die meisten Modelle, UD-Q4_K_M fuer Mistral 119B und
  UD-Q4_K_XL fuer DeepSeek V4 Flash.
- Die darunterliegende `extreme`-Suite und CLI-Validierung bleiben fuer
  Automatisierung und fortgeschrittene/manuelle Nutzung verfuegbar.


### Benchmark-Haertung: Dauerlast, CPU-Timeouts und GPU-Overload

- Der kombinierte CPU/GPU-Dauerlasttest teilt die verfuegbaren CPU-Threads
  standardmaessig 75/25 zwischen CPU-Only- und GPU-Server auf, um die in
  Langlaeufen beobachtete Ueberbuchung und CPU-Request-Timeouts zu vermeiden.
- CPU- und GPU-Benchmarks besitzen getrennte Zeitlimits; das Long-Preset erlaubt
  fuer langsame CPU-only-Laeufe bis zu 14400 Sekunden.
- `gpu_overload` bleibt ein ausdruecklicher Stresstest. Erwartete Lade-, OOM-
  oder Timeout-Grenzen bei bewusst zu grossen Full-GPU-Modellen werden als
  `skipped_capacity` statt als generischer Benchmarkfehler ausgewiesen.
- `summary.json` speichert die Hardware-Auswahl; normale GPU- und
  `gpu_overload`-Laeufe werden beim Vergleich als unterschiedliche Modi erkannt.
- CI-Fix: Die neue Soak-Threadaufteilung erfuellt Ruff/SIM108.


### Immer volle Leistung: Energieplan und Power-Limits unter Linux und Windows

- Neu: Vor jedem `llmbench run` und `llmbench stress-*` stellt llmbench die
  Maschine auf volle Leistung und laesst sie standardmaessig auch danach so.
  Linux: power-profiles-daemon/tuned, ACPI-Plattformprofil, CPU-Governor,
  Energy-Performance-Preference, Turbo/Boost, `scaling_max_freq`,
  Intel-RAPL-Limits, PCIe-ASPM, NVIDIA Persistence Mode und Power-Limit,
  AMD-GPU-Power-Cap und DPM-Level. Windows: eigener Energieplan auf Basis von
  "Ultimative Leistung" (100 % Prozessorleistung, aggressiver Boost, kein Core
  Parking, kein ASPM, kein Standby) und NVIDIA-Power-Limit.
- `llmbench performance on|off|status`; `off` stellt exakt die Werte von vor
  llmbench wieder her (gespeichert in `.runtime/performance_state.json`).
- Neuer Konfigurationsabschnitt `performance` (`enabled`, `restore_after_run`,
  `use_sudo`) und Schalter `--no-performance-mode`. Was ohne root/Administrator
  nicht gesetzt werden konnte, steht in der Ausgabe und in `summary.json`.

### Neue llama.cpp-Builds: `--no-mmap` durch `--load-mode` ersetzt

- Fix: Aktuelle llama.cpp-Builds kennen `--no-mmap`/`--mlock` nicht mehr
  (ersetzt durch `-lm/--load-mode`). CPU-Only-Profile liessen `llama-server`
  deshalb mit `error: invalid argument: --no-mmap` abbrechen (Dauerlasttest,
  Endpoint- und Stresstests). llmbench fragt jetzt einmal `--help` ab und nutzt
  bei neuen Builds `-lm none` bzw. `-lm mlock`, bei alten weiter die alten Flags.
- `llama-bench` lief bei solchen Builds bisher still mit mmap weiter; jetzt wird
  korrekt ohne mmap geladen. Muss ein Build doch ohne diese Option laufen,
  erscheint eine (uebersetzte) Warnung im Terminal und in der Zusammenfassung.
- Unter Windows wird der Kernel-Prozess `System` (PID 4) nicht mehr als
  "fremder GPU-Prozess" gemeldet.

### llama-server-Startfehler werden sofort und mit echtem Grund gemeldet

- Fix: Beendete sich `llama-server` direkt beim Start (Absturz, abgelehnter
  Parameter, ...), wartete der Dauerlast-/Endpoint-/Stresstest bis zu 300 s und
  meldete dann nur `llama-server wurde nicht bereit: All connection attempts
  failed`. Jetzt wird der beendete Prozess sofort erkannt; die Meldung nennt den
  Exitcode lesbar (z. B. `0xC0000005 – Absturz`), die letzten Zeilen des
  Server-Logs und den Log-Pfad.
- Ein bereits belegter Port wird vor dem Start erkannt und klar gemeldet.
- Windows-Setup: Die Startprobe prueft neben `llama-bench` jetzt auch
  `llama-server --version`; stuerzt der Server-Build ab, greift die
  Fallback-Kette (naechster CUDA-Build, Vulkan, CPU).
- Vor jedem Test wartet die Messung bis zu 15 s, bis die GPU vom vorigen Test
  zur Ruhe gekommen ist; der Hinweis "GPU war bereits vor dem Testlauf
  ausgelastet" erscheint nur noch, wenn sie danach weiter ausgelastet ist.
  Die Monitor-Hinweise sind jetzt uebersetzt.

### Windows: llama.cpp weicht automatisch auf einen lauffaehigen Build aus

- Fix: Stuerzte der gewaehlte llama.cpp-Build beim ersten Start ab (z. B.
  `cuda-13.4` mit Exitcode `-1073741819` = `0xC0000005`, Zugriffsverletzung),
  brach das komplette Setup ab. Jetzt probiert das Setup eine Liste von Builds
  nacheinander: passende CUDA-Version (hoechste <= der vom Treiber gemeldeten),
  weitere derselben Hauptversion, aeltere CUDA-Hauptversion (z. B. `cuda-12.4`),
  Vulkan, CPU. Der erste Build, der startet, wird installiert.
- GPUs unter Compute Capability 7.5 (z. B. Pascal) ueberspringen CUDA-13-Builds;
  Grafikkarte und Compute Capability werden angezeigt.
- Verstaendliche Fehlercodes statt Zahlen (Absturz, fehlende DLL, fehlender
  CPU-Befehlssatz); Ausgabe aller Startproben in `.runtime/llama-probe.log`.
- Warnung, wenn statt CUDA nur Vulkan/CPU laeuft (Ergebnisse dann nicht mit
  CUDA-Servern vergleichbar). Ein bewusst gewaehlter Ausweich-Build wird im
  Zustand vermerkt und beim naechsten Start nicht wieder durch den
  abstuerzenden Build ersetzt.
- `LLMBENCH_LLAMACPP_BUILD_BACKEND=auto|cuda|vulkan|cpu` gilt jetzt auch unter
  Windows.
- Paketauswahl und Installation liegen im neuen Modul
  `scripts/lib/LlamaCpp.psm1` und sind mit pwsh-Tests abgedeckt.

### Setup: NVIDIA-Treiberpruefung, Neustart-Fortsetzung, Backend-Auswahl

- Windows: Vor dem Docker-GPU-Setup wird geprueft, ob eine NVIDIA-Karte und ein
  ausreichend neuer Treiber (ab 580, noetig fuer das CUDA-13-Image) vorhanden
  sind. Fehlt er oder ist er zu alt, gibt es eine klare Meldung und das Angebot,
  die offizielle NVIDIA-Treiberseite zu oeffnen - Treiber werden nie still
  installiert. WSL/Docker werden dann gar nicht erst installiert; der
  Auto-Modus macht nativ weiter.
- Braucht eine Installation einen Neustart, bietet das Setup an, nach der
  naechsten Anmeldung automatisch weiterzumachen (einmaliger RunOnce-Eintrag)
  und Windows direkt neu zu starten. Gilt jetzt auch fuer `START_BENCHMARK.bat`.
- Neue Backend-Auswahl im Setup (`python -m llmbench.backend_select`, Windows
  und Linux): Tabelle mit Status und Download-Groesse, Rueckfrage vor jedem
  Image-Download, anschliessend Wahl des Standard-Backends (`tools.backend`).
  Ohne Docker wird nichts versucht; ein fehlgeschlagenes optionales Backend
  bricht das Setup nicht ab.

### Sprachsystem ueberall + einheitliche Terminal-Oberflaeche

- Die Sprache (Deutsch/English) wird jetzt **ganz am Anfang** von
  `setup.bat`/`setup.sh` bzw. der Start-Skripte gewaehlt, in `.runtime/language`
  gespeichert und ueberall genutzt: Installer-Skripte, Python-CLI, Berichte und
  Docker-Container (`LLMBENCH_LANG` wird ueber `compose.yaml` durchgereicht).
- Alle Windows-Skripte (PowerShell) und Linux/macOS-Skripte (Bash) holen ihre
  Texte aus `scripts/locales/{de,en}.psd1` bzw. `{de,en}.sh` und nutzen
  gemeinsame UI-Helfer (`scripts/lib/UI.psm1`, `scripts/lib/ui.sh`): Kopfzeile,
  Abschnittslinien, farbige `[+]`/`[OK]`/`[!]`/`[X]`-Meldungen, nummerierte
  Menues mit markierter Vorauswahl, Ja/Nein-Fragen (`j/n` bzw. `y/n`) und ein
  Download-Fortschrittsbalken mit Tempo und Restzeit.
- `setup.bat`/`START_BENCHMARK.bat` sind nur noch duenne Starter; die Logik
  liegt in `scripts/SETUP.ps1` bzw. `scripts/START_BENCHMARK.ps1`.
- Modellauswahl, Setup-Wizard, Stresstests, Backend-Installation und
  Docker-Meldungen sind uebersetzt; die Modellauswahl zeigt eine Tabelle.
- Linux: `setup.sh` fragt jetzt ebenfalls vor jeder Installation (Python,
  Docker Engine, Compose-Plugin, NVIDIA Container Toolkit) und laeuft mit der
  Bash 3.2 von macOS.
- Neuer Test `tests/test_i18n_coverage.py` stellt sicher, dass jeder Text in
  allen Sprachen vorhanden ist; `tests/test_installer_scripts.py` fuehrt die
  Installer-Skripte mit Attrappen tatsaechlich aus (pwsh/bash).
- Fix: `llmbench bootstrap` (bei jedem Start ausgefuehrt) hat die gewaehlte
  Sprache in `benchmark.yaml` stets auf Deutsch zurueckgesetzt.
- Fix: Statusangaben "Zeitueberschreitung" erschienen in englischen Berichten
  auf Deutsch; fuenf PDF-Beschriftungen hatten keine englische Uebersetzung.

### Windows-Setup installiert fehlende Komponenten nach Rueckfrage

- `setup.bat` erkennt fehlendes WSL2/Ubuntu, Docker Desktop und Python 3.10+,
  fragt jeweils `[J/n]` und laedt/installiert die Komponente dann automatisch
  (Docker Desktop ueber winget bzw. offiziellen Installer, Python ueber den
  bestehenden SHA256-geprueften Bootstrap).
- Docker Desktop wird bei Bedarf gestartet und ggf. auf Linux-Container
  umgeschaltet; `setup.bat` wartet bis zu 5 Minuten, bis es bereit ist.
- Braucht eine Installation einen Neustart, endet das Setup mit einer klaren
  Meldung (Exitcode 3010) statt mit PowerShell-Stacktrace und faellt nicht
  mehr faelschlich auf den Native-Modus zurueck.
- `LLMBENCH_AUTO_INSTALL=1` installiert ohne Rueckfrage, `=0` nie.

### Bisherige Änderungen für v1.6.0

#### vLLM als zweites Backend (ueber Docker)

- Neues Backend `vllm`: `tools.backend: vllm` in `benchmark.yaml` benchmarkt
  einen vLLM-Server statt llama.cpp. vLLM laeuft dabei ausschliesslich als
  Docker-Container (offizielles Image `vllm/vllm-openai`) - kein lokales
  pip/venv-Setup noetig, und Windows (Docker Desktop/WSL2) sowie Linux
  (natives Docker) verhalten sich dadurch identisch.
- Prompt-/Generation-/Long-Context-Messungen laufen ueber kalibrierte
  HTTP-Requests gegen die OpenAI-kompatible `/v1/completions`-Schnittstelle
  (neues Modul `llmbench/http_bench.py`), inklusive Schutz gegen vLLMs
  Prefix-Caching (jeder Fuellprompt bekommt eine eindeutige Nonce, damit
  Wiederholungen nicht versehentlich einen Cache-Hit statt echter
  Prompt-Verarbeitung messen).
- Neue Befehle `llmbench install-backend --backend vllm` und
  `llmbench uninstall-backend --backend vllm [--purge-models]`: automatische
  Installation (Image-Pull) und restlose Deinstallation (Container, Image,
  optional das Modell-Volume) - kein Backend darf install-only sein.
- `llmbench compare --strict` lehnt jetzt Vergleiche zwischen Laeufen mit
  unterschiedlichem Backend ab (z. B. llama.cpp gegen vLLM), da Tokens/s
  zwischen Backends nicht direkt vergleichbar sind.
- `BenchmarkBackend` (Basisklasse fuer alle Backends) hat zwei neue,
  optionale Hooks `begin_profile`/`end_profile` fuer Backends, die den
  Server einmal pro Profil statt einmal pro Testart starten wollen -
  bestehende llama.cpp-Konfigurationen sind davon unberuehrt.

#### AMD-GPU-Live-Telemetrie (rocm-smi)

- Neuer `AmdProvider` liefert erstmals laufende GPU-Auslastung, VRAM,
  Temperatur und Power fuer AMD-GPUs (`rocm-smi --json`), bisher gab es dort
  nur einmalige Hardware-Erkennung ohne Live-Werte.
- Bei mehreren gleichzeitig vorhandenen GPU-Herstellern nutzt ein neuer
  `CompositeProvider` jetzt alle verfuegbaren Quellen parallel, statt wie
  bisher nur den erstbesten Hersteller zu beruecksichtigen.
- Fix: `telemetry_source` in den Ergebnisdateien wurde bei Nicht-NVIDIA-
  Quellen faelschlich als `cpu_only` gemeldet, obwohl echte GPU-Messwerte
  vorlagen.

#### Projekt-Infrastruktur

- Neu: `CONTRIBUTING.md`, `ROADMAP.md`, GitHub-Issue-/PR-Vorlagen unter
  `.github/` - Grundlage fuer die geplante Erweiterung um weitere Backends
  (Ollama, TGI) und GPU-Hersteller (Intel), siehe `ROADMAP.md`.

## 1.4.1

### Energiesparmodus-Warnung fuer Linux-Desktops (z. B. Ubuntu 24.04 LTS)

- `llmbench doctor` erkennt jetzt zusaetzlich das aktive Profil von
  `power-profiles-daemon` (Standard auf Ubuntu Desktop mit GNOME) und warnt,
  wenn es nicht auf "performance" steht - Ubuntu Desktop startet
  standardmaessig im Profil "balanced", was gegenueber Servern mit festem
  `cpupower`-Governor spuerbar Tokens/s kostet und Serverver­gleiche
  verfaelscht. Empfohlener Fix wird direkt mitgeliefert
  (`sudo powerprofilesctl set performance` bzw. `sudo cpupower frequency-set
  -g performance`, falls kein `power-profiles-daemon` laeuft).
- `hardware.json`/`report.html`/`report.pdf` zeigen im Feld "Energieplan"
  jetzt zusaetzlich zum CPU-Governor das aktive power-profiles-daemon-Profil
  an, falls vorhanden.

## 1.4.0

### Automatische llama.cpp-Installation unter Linux/macOS

- `setup.sh`, `START_BENCHMARK.sh` und `llmbench setup` installieren
  llama.cpp jetzt automatisch, statt mit einer Fehlermeldung abzubrechen,
  wenn `llama-bench`/`llama-server` unter `tools/llama.cpp/` fehlen -
  analog zum bisherigen Windows-Verhalten in `START_BENCHMARK_CORE.ps1`.
- Neues Modul `llmbench/llama_cpp_setup.py` laedt den passenden vorgebauten
  Release von GitHub (`ggml-org/llama.cpp`): bei erkannter GPU zuerst einen
  Vulkan-Build (`llama-*-bin-ubuntu-vulkan-<arch>.tar.gz`, funktioniert auch
  auf NVIDIA-/AMD-/Intel-GPUs, da llama.cpp fuer Linux keine vorgebauten
  CUDA-Pakete veroeffentlicht), sonst bzw. wenn der Vulkan-Build auf dem
  Zielsystem nicht startet (z. B. fehlender Vulkan-Treiber) automatisch
  einen CPU-Build (`llama-*-bin-ubuntu-<arch>.tar.gz`). macOS nutzt den
  passenden `llama-*-bin-macos-<arch>.tar.gz`-Release (Metal ist bei arm64
  bereits eingebaut).
- Neuer Befehl `llmbench install-llama-cpp [--root .] [--tag b10604] [--force]`
  fuer die manuelle Installation oder ein festes Build-Pin, analog zu
  `START_BENCHMARK.bat -LlamaCppTag`. Respektiert wie unter Windows
  `llama-cpp-version.txt` bzw. die Umgebungsvariable `LLMBENCH_LLAMACPP_TAG`.
- Ein bereits vorhandener, lauffaehiger Build wird nicht neu heruntergeladen
  (Pruefung ueber `.llama-build.json` und einen Startprobe-Aufruf).

### Farbige Ergebnisuebersicht im Terminal

- `llmbench run` zeigt die Ergebnisse nach jedem Lauf jetzt zusaetzlich direkt
  im Terminal an - mit denselben Abschnitten wie `report.html`/`report.pdf`
  (Hardware-Karten, Testbedingungen, Bench-/Telemetrie-Tabellen je Profil,
  Endpoint- und Dauerlastwerte, Hinweise), farbig formatiert ueber `rich`.
  Praktisch fuer Linux-Server, die per SSH ohne Desktop betrieben werden und
  wo man `report.html`/`report.pdf` nicht direkt oeffnet.
- `--plain` sowie eine Umleitung in eine Datei (kein echtes Terminal) schalten
  automatisch auf die bisherige einfache Klartexttabelle ohne Farben und
  Rahmen um.

### Dauerlast-Test (CPU + GPU gleichzeitig)

- Neuer Testtyp `soak`: startet einen CPU-Only- und einen GPU-Server
  gleichzeitig und haelt beide ueber laengere Zeit unter Dauerlast, um
  thermisches Throttling sichtbar zu machen. Die bisherigen pp/tg-Tests
  dauern nur Sekunden - zu kurz, um die Hardware ueberhaupt ins thermische
  Gleichgewicht zu bringen.
- Laeuft standardmaessig als Teil jedes `llmbench run`: ein kurzer Durchgang
  (`soak.duration_short_seconds`, Standard 5 Minuten) und ein langer
  (`soak.duration_long_seconds`, Standard 30 Minuten).
- Throttling-Heuristik: Tokens/s im fruehen Teil des Laufs (10-30 %) gegen
  Tokens/s im spaeten Teil (70-100 %) verglichen; ein Rueckgang ueber
  `soak.throttle_tps_drop_fraction` (Standard 15 %) gilt als Hinweis auf
  Throttling und erscheint als Warnung im Bericht.
- `llmbench bootstrap` legt fuer neu erkannte Modelle jetzt automatisch ein
  `CPU-Only`-Profil (`gpu_layers: 0`) zusaetzlich zu `Full-GPU` an - noetig
  als Grundlage fuer den Soak-Test, macht den reinen CPU-Pfad aber auch fuer
  die normalen pp/tg-Tests direkt vergleichbar.
- Ergebnisse stehen in `report.html`, `report.pdf`, `summary.json`
  (`models[].soak`) sowie in `comparison.html` und `comparison.pdf`.
- `ResourceMonitor` kann jetzt mehrere Zielprozesse gleichzeitig als "eigene"
  Last markieren (`set_target_pids`), damit sich CPU- und GPU-Server im
  Soak-Test nicht gegenseitig als Fremdlast melden.
- Abschaltbar ueber `soak.enabled: false`.

### Hardware-Auswahl (`--hardware`)

- Neue Option `llmbench run --hardware {cpu,gpu,both}` (Standard `both`):
  beschraenkt den Lauf auf Profile mit `gpu_layers: 0` (`cpu`), auf Profile
  mit `gpu_layers` ungleich 0 (`gpu`, inklusive Hybrid-Profile) oder testet
  alle Profile (`both`).
- Der Soak-Test laeuft nur bei `both`, da er CPU und GPU gleichzeitig
  braucht; bei `cpu` oder `gpu` wird er uebersprungen und das steht als
  Hinweis im Bericht.
- Passt ein Modell zur gewaehlten Hardware kein Profil, wird es
  uebersprungen (Hinweis im Bericht) statt den Lauf abzubrechen; ebenso der
  Endpoint-Test, falls er ein passendes Profil braucht.
- `START_BENCHMARK.bat` und `START_BENCHMARK.sh` fragen die Auswahl jetzt
  interaktiv ab, direkt nach der Frage nach der Testdauer.

## 1.3.0

### Live-Anzeige waehrend des Laufs

- Neue Statuszeile im Terminal: laufender Test, verstrichene Zeit, Fortschritt
  aus `llama-bench --progress`, GPU-Auslastung, VRAM, Leistungsaufnahme,
  Temperatur und eine Restzeitschaetzung. Bisher war waehrend eines Laufs
  ueberhaupt nichts zu sehen.
- Die Ausgabe von `llama-bench` wird jetzt nebenlaeufig mitgelesen statt
  komplett abgefangen. Fortschrittsmeldungen sind mit Wagenruecklauf statt
  Zeilenumbruch getrennt; das wird eigens behandelt.
- Kennt der installierte Build `--progress` nicht, wird der Test einmal ohne
  wiederholt statt zu scheitern.
- Jedes Einzelergebnis erscheint sofort nach seinem Test, nicht erst im Bericht.
- Die Restzeit wird je Testart gemittelt: ein Long-Context-Test dauert ein
  Vielfaches eines Prompt-Tests, ein Gesamtmittel waere deutlich daneben.
- Ohne Terminal (Umleitung in eine Datei) schaltet die Anzeige selbsttaetig auf
  einzelne Zeilen um. Erzwingbar mit `llmbench run --plain`.
- Am Ende steht eine Ergebnistabelle direkt im Terminal.

### PDF-Bericht

- Jeder Lauf erzeugt zusaetzlich `report.pdf`: Serverdaten, Nachweis der
  Testbedingungen, Ergebnistabellen und Balkendiagramme je Modell und Profil,
  Telemetrie und Endpoint-Werte.
- Prompt Processing und Text Generation bekommen getrennte Diagramme. Auf einer
  gemeinsamen Skala waeren die Generierungsbalken nicht mehr ablesbar.
- Schlaegt die PDF-Erzeugung fehl, bleibt der Lauf gueltig; der Grund landet als
  Hinweis in `summary.json`.
- Neue Abhaengigkeit: `reportlab`.

### Web-Dashboard entfernt

- `llmbench serve`, `llmbench/server.py` und der gesamte `web/`-Ordner sind
  entfallen, ebenso die Abhaengigkeiten `fastapi` und `uvicorn` und das
  Extra `[web]`. Die Live-Anzeige im Terminal ersetzt es.

## 1.2.0

### Reproduzierbarkeit

- `summary.json` enthaelt jetzt die tatsaechlich verwendete Konfiguration,
  einen Konfigurations-Fingerabdruck, die llmbench-Version, den
  llama.cpp-Build und den SHA256 der llama-bench-Programmdatei.
- `llmbench compare` prueft vor dem Vergleich, ob die Laeufe ueberhaupt
  vergleichbar sind: Konfiguration, llama.cpp-Build, Modell-SHA256 und
  Profileinstellungen. Abweichungen stehen oben im Bericht.
- Neuer Schalter `llmbench compare --strict` fuer Exitcode 1 bei Abweichungen.
- Die automatische Suche nach llama.cpp durchsucht nicht mehr Arbeitsverzeichnis,
  PATH und Systempfade. Damit kann die bewusst eingefrorene Version nicht mehr
  unbemerkt durch eine andere ersetzt werden. Alte Verhalten per
  `--allow-system-search`.
- Die Modellerkennung durchsucht nur noch den Modellordner des Projekts,
  nicht mehr `C:/llm_models` oder `~/.cache/llama.cpp/models`.
- Modellnamen werden eindeutig vergeben. Zwei GGUF-Dateien mit gleichem
  Dateinamen ueberschreiben sich nicht mehr gegenseitig im Ergebnisordner.
- Ergebnisordner tragen UTC-Zeitstempel.

### Messmethodik

- `llama-server` wird mit denselben Kernparametern gestartet wie `llama-bench`
  (Batch, UBatch, Flash Attention, KV-Cache-Typen).
- Endpoint-Tests setzen `ignore_eos` und einen festen Seed, damit die
  Tokenzahl pro Request nicht mehr schwankt.
- Neue Aufwaermlaeufe vor der Messung (`endpoint.warmup_requests`).
- `benchmark.timeout_seconds` begrenzt jeden Einzeltest; Ueberschreitungen
  werden als `timeout` im Ergebnis vermerkt statt den Lauf haengen zu lassen.
- Der Monitor erkennt fremde Prozesse auf der GPU und vermerkt sie als Warnung;
  ausserdem wird ein Ruhewert vor der Last erfasst.
- Der Windows-Energieplan bzw. der Linux-CPU-Governor wird mit erfasst.

### Berichte

- Fehlgeschlagene und abgebrochene Tests sind im Vergleich als solche sichtbar
  statt als leere Zelle.
- Der Vergleich enthaelt jetzt auch Endpoint-Ergebnisse (System-TPS, TTFT) und
  eine Effizienztabelle in Tokens/s pro Watt.
- Alle GPUs werden angezeigt, nicht nur die erste.
- Fehlende TTFT-Werte erscheinen als "—" statt als 0,00 ms.
- Rohsamples der Telemetrie liegen nur noch in `raw_*.json`; `summary.json`
  bleibt dadurch auch nach langen Laeufen handhabbar.
- Berichte unterstuetzen den Dunkelmodus.

### Web-Dashboard

- Die CORS-Freigabe fuer beliebige Herkuenfte wurde entfernt.
- Zustandsaendernde Endpunkte pruefen die Fetch-Metadaten des Browsers.
  Eine fremde Webseite kann keine Benchmarks mehr starten und die
  Konfiguration nicht mehr ueberschreiben.
- `/api/runs/{id}` prueft den Pfad; Zugriffe ausserhalb des Ergebnisordners
  werden abgewiesen.
- `GET /api/config` liefert den Dateiinhalt wieder korrekt (war immer leer).
- Beim Speichern wird `benchmark.yaml.bak` angelegt, die Konfiguration
  validiert und `flash_attention` normalisiert.
- `--allow-remote` gibt das Dashboard bewusst ins Netz frei und erzwingt
  dann ein Zugriffstoken.

### Windows-Setup

- `START_BENCHMARK_CORE.ps1` ermittelt das llama.cpp-Release nicht mehr über
  `/releases/latest`. Diese Adresse liefert bei llama.cpp ein altes Release
  ohne Windows-Pakete, wodurch das Setup mit "Kein passendes llama.cpp-Asset
  gefunden" abbrach. Stattdessen wird die Release-Liste durchgegangen und das
  neueste Release genommen, das die benötigten Dateien wirklich enthält.
- Der llama.cpp-Build lässt sich festschreiben: `llama-cpp-version.txt`,
  Parameter `-LlamaCppTag` oder Umgebungsvariable `LLMBENCH_LLAMACPP_TAG`.
  Ohne Vorgabe hing die installierte Version davon ab, wann das Setup lief.
- Die CUDA-Erkennung greift auf die Treiberversion zurück, wenn der Kopf von
  `nvidia-smi` sich nicht auswerten lässt, und schreibt in die Ausgabe, woher
  der Wert stammt. Vorher fiel sie stillschweigend auf cuda-12.4 zurück.
- Alle PowerShell-Skripte werden als UTF-8 **mit BOM** gespeichert. Windows
  PowerShell 5.1 las sie sonst als ANSI, was jeden Umlaut zerlegte
  ("Systemprüfung" wurde zu "SystemprÃ¼fung").
- `START_BENCHMARK.bat` und `UPDATE_DEPENDENCIES.bat` reichen Argumente durch.
- Der Wrapper übergibt die Parameter per Hashtable-Splatting an das
  Core-Skript. Mit Array-Splatting konnte `-Config` als Wert durchrutschen,
  sodass `benchmark.yaml` im nächsten Parameter landete. Beide Skripte
  nutzen jetzt `[CmdletBinding()]` und binden gar nicht mehr positional.
- Ein vorgegebener llama.cpp-Tag wird auf Plausibilität geprüft, und ein
  nicht existierendes Release meldet das im Klartext statt als roher
  HTTP-404 aus `Invoke-RestMethod`. Das GitHub-Anfragelimit wird ebenfalls
  als solches benannt.
- Neue Vorlage `llama-cpp-version.txt` im Projektordner.
- Die Startprobe nach der Installation nutzt `--list-devices`; `llama-bench`
  kennt kein `--version`. Sie wertet zusätzlich aus, ob die Backends geladen
  wurden, und läuft über `Start-Process` mit getrennten Ausgabekanälen, damit
  stderr nicht als `NativeCommandError` die Meldung unlesbar macht.
- `llmbench doctor` prüft die Langformen der benötigten Optionen
  (`--flash-attn`, `--n-depth`, …). Die Kurzform `-d` kam auch in `-dev` und
  `--delay` vor und wäre nie als fehlend erkannt worden. Der Bericht zeigt
  jetzt die vom Build erkannten Geräte.
- Das Windows-Setup installiert das Paket jetzt mit den Web-Extras, wie
  `setup.bat` auch.

### Sonstiges

- Version an allen Stellen auf 1.2.0 vereinheitlicht.
- `setup.sh` und `setup.bat` installieren das Paket samt Web-Extras.
- `endpoint.api_key` wird jetzt tatsaechlich als Authorization-Header gesendet.
- Der Einrichtungsassistent fragt nach dem Servernamen.
- `llmbench doctor` prueft unterstuetzte llama-bench-Flags, VRAM-Passung
  und freien Speicherplatz.
- Ruff-Konfiguration in `pyproject.toml`, alle Befunde behoben.

## 1.1.1

- `winget` ist fuer die Python-Installation nicht mehr erforderlich.
- Fehlt Python 3.10+, wird Python 3.12.10 direkt von `python.org` heruntergeladen.
- Python wird projektlokal unter `.runtime/python` installiert; keine PATH-Aenderung
  und keine systemweite Installation erforderlich.
- Der offizielle Python-Installer wird vor der Ausfuehrung per SHA256 geprueft.
- Windows x64 und ARM64 werden unterstuetzt.
- `scripts/START_BENCHMARK.ps1` ist jetzt ein Bootstrap-Wrapper, sodass auch der
  direkte PowerShell-Start ohne winget funktioniert.

## 1.1.0

- Windows-One-Click-Setup ueber `START_BENCHMARK.bat`.
- Python 3.12 wird bei Bedarf automatisch eingerichtet.
- Virtuelle Umgebung und Python-Abhaengigkeiten werden automatisch eingerichtet.
- Aktuelles offizielles `llama.cpp`-Release wird automatisch geladen.
- Automatische Auswahl von CUDA 13.3, CUDA 12.4 oder CPU-Build.
- Passende CUDA-Runtime-DLLs werden automatisch installiert.
- Installierter llama.cpp-Build wird fuer reproduzierbare Tests eingefroren.
- `UPDATE_DEPENDENCIES.bat` fuer bewusstes Dependency-/llama.cpp-Update.
- Automatische Erkennung von GGUF-Modellen unter `models/`.
- Neue Modelle werden automatisch in `benchmark.yaml` eingetragen.
- Download-Verzeichnisse und GGUF-Dateien werden von Git ausgeschlossen.
- Neue Bootstrap-Tests.
