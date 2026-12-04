# Zulassung und Auswertung des Wortbetonungstrainings

Dieser Ordner verbindet die numerische Rückgabe des Betonungspools mit der Entscheidung des Autors über die Trainingsdaten. Die Referenzen, Ergebnisordner und Audiodaten verbleiben am ursprünglichen Speicherort. Für die wissenschaftliche Rechnung ist nach Übernahme der neuen Dateien der Einstieg dieses Repositorys vorgesehen.

## Ausgangsdaten prüfen und Entscheidungsblatt erzeugen

Die folgenden Befehle laufen lokal. Claude setzt die Pfade und den Hash aus dem Packprotokoll vor der Übergabe an den Autor ein.

```powershell
& "<Repository>/experiments/emphasis_admission/run_stop2.ps1" -ProjectRoot "<Projektwurzel>" -Referenzstatus
& "<Repository>/experiments/emphasis_admission/run_stop2.ps1" -ProjectRoot "<Projektwurzel>" -Archive "<Numerische Rückgabe.tar.gz>" -Sha256 "<SHA-256 aus dem Packprotokoll>" -Output "<Neuer Entscheidungsordner>"
```

Der erste Aufruf kontrolliert die sechs lokalen Referenzen. Der zweite prüft das Archiv, rechnet den strengen und den detaillierten Vergleich je Instrument nach und liefert das Entscheidungsblatt. Es enthält die 24 Varianten der Zulassung nach natürlichen Wortgrenzen und die Schwellen für das überwachte Ausgangsmodell bei Ziehung 61. Für jede Abweichung wird eine ausdrücklich dokumentierte Entscheidung mit den Hashes der beiden Instrumentberichte benötigt. Simulierte Rückgaben haben einen eigenen technischen Eingang.

## Vom Blatt bis zum Training

Der Autor entscheidet über Instrumentabweichungen, Bereichsregel und Schranken. `materialize_chosen.py` ordnet der genehmigten Regel die Einzelurteile zu. `stop2_to_handoff.py` prüft die Belege, erstellt gerichtete Vergleiche mit `write_directed_tables.py` und übergibt die Tabellen an `bundle_preparation/prepare_long_inputs.py`. Der Langtrainer benötigt das begleitende Generationsbündel und die am Cluster vorhandenen Aufnahmen. `cluster/build_long_cpu.sh` bereitet die Dateien auf dem Cluster vor, `cluster/check_long_cpu.sh` führt den Eingangscheck aus. `cluster/emphasis_dpo_submit.sh` reicht den Job mit bedingter Fortsetzung ein. `read_first_window.py` liest die Zeit für Training und Monitor nach den ersten 50 Updates. Für die Auswertung eines trainierten Standes vergleicht `read_cluster_bars.py` die Rückgaben für Ausgangs- und Präferenzmodell mit denselben registrierten Bedingungen.

Die Portierungsprobe verarbeitet 116.820 künstliche Instrumentzeilen. Ihre 30 wissenschaftlichen Dateien stimmen byteweise mit der lokalen Referenzfassung überein. Das übergeordnete Laufprotokoll identifiziert die tatsächlich ausgeführte Programmfassung, wodurch sich sein Hash und der darauf verweisende Pfad ändern. Der Zulassungs- und Übergabecheck bestätigte zusätzlich 13 Ausgabetabellen und Belege sowie 17 Übergabedateien byteweise. Die Anzahl wissenschaftlich zugelassener Paare ergibt erst der Lauf auf den wirklichen Messungen.

## Voraussetzungen für diesen Stand

Die Quellen basieren auf `2b809da6931cc3e65a27cc1751e226366cfca00f` mit der separat freigegebenen dreiteiligen Langtrainer-Änderung und der vorgeschlagenen Messkette. Das Installationsmanifest bindet die benötigten Versionen. Beim produktiven Einsatz ist der tatsächlich verwendete Commit im Laufbeleg festzuhalten. Die Prüfsummen für das erst nach Freigabe zurückkehrende Archiv, die Entscheidungen und die GPU-Vergleichstabellen werden beim Einlesen mit ihren jeweiligen Belegen geprüft. Nachstehend ist der Stand bei Erstellung des Vorschlags dokumentiert.

| Purpose | Source relative to project | SHA-256 |
|---|---|---|
| Historical detector and recognition transcription | `CodexExperiments/emphasis_long_step3_20261204/scoring/wide_parity/reference.jsonl` | `81e87625a52bcd30897c1674343b79d848814d99170b8741ca9143819daebd79` |
| Historical acoustic functionals | `CodexExperiments/emphasis_long_step3_20261204/scoring/wide_parity/acoustics.jsonl` | `7fe12a532eb53b9ec4cc87be70696bd4d139507ee4b9b17c00a1bf51620bea9f` |
| Historical acoustic functionals | `CodexExperiments/emphasis_long_step3_20261204/scoring/wide_parity/acoustics.receipt.json` | `737c3a7715f11191ebc93f5c288e3c8ec4c4db587e4393b815e732255319985a` |
| Historical classifier references and completion receipts | `CodexExperiments/emphasis_long_step3_20261204/scoring/wide_parity/wavlm.jsonl` | Pending local measurement. |
| Historical classifier references and completion receipts | `CodexExperiments/emphasis_long_step3_20261204/scoring/wide_parity/wavlm.receipt.json` | Pending local measurement. |
| Historical classifier references and completion receipts | `CodexExperiments/emphasis_long_step3_20261204/scoring/wide_parity/audiojev.jsonl` | Pending local measurement. |
| Historical classifier references and completion receipts | `CodexExperiments/emphasis_long_step3_20261204/scoring/wide_parity/audiojev.receipt.json` | Pending local measurement. |
| Historical word acoustics | `CodexExperiments/emphasis_long_step3_20261204/word_range/measurements/words_0_of_2.jsonl` | `ecc973c238e09a7e20afac0a1e1667473cc3f890727e098c95bcdaa01f2238f1` |
| Historical word acoustics | `CodexExperiments/emphasis_long_step3_20261204/word_range/measurements/words_0_of_2.receipt.json` | `9814f7894101f093292a4dce665c0b3c8cb13712837bf107ee59764a09614840` |
| Historical word acoustics | `CodexExperiments/emphasis_long_step3_20261204/word_range/measurements/words_1_of_2.jsonl` | `9c2bcb6adb332d4c2fbb468a7698af642ba9596fe0b620e37092f337622805d6` |
| Historical word acoustics | `CodexExperiments/emphasis_long_step3_20261204/word_range/measurements/words_1_of_2.receipt.json` | `96f7631c2fbe6a24d311d0f2da5f9c40f8fdf887d8ac4cfa5264960464a19015` |
| Historic and long generation identity | `local_runs/control/emphasis_pool_wide_20261202/bundle/requests.jsonl` | `49e780a4bf6489fd61c7524a4bfb1c6c7ed03fa50c06fe6f6c953706446a834f` |
| Historic and long generation identity | `local_runs/control/emphasis_pool_wide_20261202/generated/run.json` | `5350bc2bd874cd86bb293af60264c656aa5061cc7670e6befd26f2d755afa939` |
| Historic and long generation identity | `local_runs/control/emphasis_pool_wide_20261202/generated/generated_1of2.jsonl` | `2e69dd08195f95c855f6719ad587616e37fd93484b1251f5c19d1232efbc317e` |
| Historic and long generation identity | `local_runs/control/emphasis_pool_wide_20261202/generated/generated_2of2.jsonl` | `0030736cfd08889897fe2f541f39402516b9b0c2f9f9fcd76e32b5d22d4948fc` |
| Historic and long generation identity | `CodexExperiments/emphasis_pool_long_20261204/transfer/bundle/bundle_receipt.json` | `8830a42cc131c43fcdf8170d39a40ed2c1409103025bb649c5da403d60681bca` |
| Historic and long generation identity | `CodexExperiments/emphasis_pool_long_20261204/transfer/bundle/requests.jsonl` | `101b4ed85cb4aa6b732de6817028ddce8aedf36f4cfb0aadec41ea522b86589b` |
| Historic and long generation identity | `CodexExperiments/emphasis_pool_long_20261204/transfer/verification/transcript_deviations.csv` | `b713fafc96ae23048e5aeedab20ccba174cfcc731bfff2239b99b7af4c436dfc` |
| Parent evaluation raster | `CodexExperiments/emphasis_long_step3_20261204/scoring/export_inputs/receipt.json` | `b09ac568dd672fa9c8db21149c3a061bcd770c83dc37f2e35a1e85571789a908` |
| Parent evaluation raster | `CodexExperiments/emphasis_long_step3_20261204/scoring/export_inputs/requests.jsonl` | `c5777c95b812f58e701b00c4b30b550cae3653807510c7e6810444055abbaee4` |
| Parent evaluation raster | `CodexExperiments/emphasis_long_step3_20261204/scoring/revision_one_visit/inputs/render_sources.json` | `5dc71cfdbc9e038b302aa8a5077f4b7b64491475b3e686b0e8a1b5ef91dcdec0` |
| Parent evaluation raster | `CodexExperiments/emphasis_first_look_v2_2026-12-01/targets.csv` | `195c5cb41374f142ff1e6242d75bca9b14054e5c9ff0e515643453682b5f49ba` |
| Real-word reference and issued calibrations | `local_runs/control/range_markers_20261203/real_words.csv` | `df1a0c2428e33e23f090c1d5b7304747bf1f03165da0e15835701acccbeb4d10` |
| Real-word reference and issued calibrations | `CodexExperiments/emphasis_long_step3_20261204/word_range/inputs_receipt.json` | `a9e4c775b9cc2f8ec1092f2046d056deed270362c2d8134305b0d8541ee9e8b2` |
| Real-word reference and issued calibrations | `CodexExperiments/emphasis_long_step3_20261204/word_range/labelled_real_measures.csv` | `c89ac7cc0e5eabbe34a0f5166de224df9e07ea1f821e533b8b5f96dbfe9e098d` |
| Real-word reference and issued calibrations | `CodexExperiments/emphasis_long_step3_20261204/word_range/real_quantiles.csv` | `cfcdc4bae12065bfd5f4849f1649ddc015e9b5c37e18d3c1e12cb948b7b50231` |
| Real-word reference and issued calibrations | `CodexExperiments/emphasis_long_step3_20261204/word_range/lexical_norms.csv` | `d83ffa791aef560e7c37267fd596c718fa108249af7a240b1508abb1c05dc9b6` |
| Real-word reference and issued calibrations | `CodexExperiments/emphasis_long_step3_20261204/word_range/variants/receipt.json` | `2a904e9b05092584eca773deaf6b68ebf383823fd068d75adc08c91a77bbb532` |
| Real-word reference and issued calibrations | `CodexExperiments/emphasis_long_step3_20261204/word_range/variants/calibration.csv` | `779f68b9eceb36d1684c0ea3a3fbaabc3fae4e7aae545dc6858bb919e15e25c5` |
| Real-word reference and issued calibrations | `CodexExperiments/emphasis_long_step3_20261204/word_range/variants/scales.csv` | `99212464c2430d573dfe3094002cf0e9d053b74c46986b8535856b972c15f409` |
| Real-word reference and issued calibrations | `CodexExperiments/emphasis_long_step3_20261204/word_range/variants/three_upper/calibration_receipt.json` | `766017f706f252e73ec155a01bab89fbc52a37ad1f1b8c598b0784ef37d47cde` |
| Real-word reference and issued calibrations | `CodexExperiments/emphasis_long_step3_20261204/word_range/variants/three_upper/deployment_bounds.csv` | `45d996b6eeb535c77990634a2f3a07e49517a4dc6e05b6484e144aada18f29d9` |
| Provenance-only hash of the historical calibration program; never imported | `CodexExperiments/emphasis_long_step3_20261204/word_range/variants/analyse.py` | `9a7b7628cbfb0076eac1eea70d36dec8a59edaabc251b10b20730f15d2f8c8b6` |
| Real spectral reference for later trained-vs-parent reading | `CodexExperiments/emphasis_long_step3_20261204/grid/real_band_reference.csv` | `31d7f52cc28a02ee98de153b0bafa59d9dff5bca74e8843022f8bd0ba2ed7cb9` |
| Existing repository dependency, checked against the long release receipt | `repo/experiments/emphasis_pool_long/compare_pool_replay.py` | `7e8232061362fd0a980ff428323d9634f1164b1c681c8fa7956a6b7a4aa98395` |

Each future return archive is identified by the full SHA-256 printed by its cluster pack job. Its manifest commits every generated journal, score shard and export witness. Its 64-digit hash cannot be known before that job completes. Each actual classifier reference must be complete for the same 1,440 IDs and audio hashes and match its own completion receipt. Optional author exceptions bind both the strict comparison report and detail by SHA-256. The technical fixture never supplies a scientific classifier reference.
