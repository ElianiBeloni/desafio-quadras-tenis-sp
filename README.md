# Quadras de tênis descobertas em São Paulo (OSM + YOLOv8-OBB + amostragem)

Desafio CloudWalk × IMPA Tech (Visão Computacional): **quantas quadras de tênis descobertas existem no município de São Paulo?**

## Resultado

| | Quadras descobertas em SP |
|---|---|
| **Estimativa principal** (detector + amostragem estratificada + correção de precisão/recall) | **≈ 1.150** (1.146) |
| Intervalo de 95 % (bootstrap) | **800 – 1.650** |
| Piso de referência: quadras já mapeadas no OSM (sem cobertura) | 662 |
| Checagem independente (captura-recaptura OSM × detector, Lincoln–Petersen) | ≈ 900 |

Leitura honesta: o número é da ordem de **1 mil quadras**, com incerteza grande (cerca de −30 % / +44 %). A principal fonte de incerteza é o *recall* baixo do detector pré-treinado (~36 %), que obriga a uma correção grande (÷ 0,36). Números exatos: `resultados/estimativa.json`; sensibilidade ao limiar: `resultados/sensibilidade_limiar.csv`.

## Notebook

`1_quadras_tenis_sp.ipynb` **só orquestra**: importa de `src/`, roda cada etapa, mostra tabelas e figuras e discute os resultados (saídas salvas). Os experimentos (ID 00–04) estão na tabela do notebook; as evidências ficam em `resultados/`.

## Parte 0 — Setup e reprodutibilidade

- Versões usadas: Python 3.12.10, torch 2.15.0+cpu, ultralytics 8.3.253 (travadas em `uv.lock`).
- Sementes: 42 (sorteio de células e de quadras do recall), 7 (bootstrap).
- Tag de execução: artefatos vão para `resultados/` (completo) ou `resultados_rapido/` (`--rapido`), via variável `QUADRAS_SAIDA`.

## Visão geral

Não existe um censo de quadras de tênis. Contar a cidade inteira por imagem de satélite (≈ 75 mil tiles) em CPU não cabe no prazo. Então:

1. **OSM** (OpenStreetMap) dá as quadras já mapeadas (662 sem cobertura) — usadas como *verdade parcial* para medir o recall do detector e como *covariável* para a amostragem.
2. Um **detector pré-treinado** (YOLOv8s-OBB, DOTA, classe `tennis court`, sem treino adicional) acha quadras em imagens de satélite.
3. Amostramos **198 células de ~1,25 km²** (66 por faixa; a faixa de maior densidade foi amostrada por inteiro) dentro do município, rodamos o detector nelas e **extrapolamos** para as 1.216 células da cidade, corrigindo pelos erros do detector.

"Descoberta" = visível de cima. Quadras cobertas/indoor não aparecem no satélite; no OSM excluímos as marcadas `covered=yes`/`indoor=yes`.

## Arquitetura

```
OSM (Overpass) ──► dados/osm_quadras.csv ──┬──────────────► estratos da grade (0 / 1-2 / 3+ quadras OSM)
limite do município ──► grade de 1.216 células (8×8 tiles z18) ──┘          │
                                                                  sorteio estratificado (198 células, semente 42)
Esri World Imagery z18 ──► cache de tiles ──► mosaicos ──► YOLOv8s-OBB ──► detecções (lat/lon, conf)
                                    │                                         │
              200 quadras OSM sorteadas ──► recall(limiar)                    ├─► precisão(limiar) (inspeção visual)
                                                          └──► estimativa = Σ_h N_h·média_h · precisão/recall  ──► IC por bootstrap
```

Arquivos em `src/`: `osm_quadras.py` (OSM), `geo.py` (tiles e limite), `imagens.py` (download + cache + mosaico), `detector.py` (YOLO + deduplicação), `amostragem.py` (grade, estratos, sorteio), `validacao.py` (detecção na amostra e recall), `figuras.py` (recortes p/ inspeção), `estimativa.py` (estimador + bootstrap), `relatorio.py` (limiar, figuras, JSON), `pipeline.py` (tudo).

## Como rodar

Requer Python ≥ 3.12 e [uv](https://docs.astral.sh/uv/). (Na máquina de desenvolvimento `uv` não estava no PATH, por isso `python -m uv`.)

```powershell
python -m uv sync
python -m uv run python -m src.pipeline            # completo (~15 min, CPU; baixa ~4.000 + ~3.200 tiles)
python -m uv run python -m src.pipeline --rapido   # demo (6 células, 15 quadras OSM; grava em resultados_rapido/)
```

Os tiles ficam em `cache/` (ignorado pelo git): rodar de novo não baixa nada. A etapa de precisão usa `resultados/rotulos_precisao.csv` (rótulos feitos à mão, versionados); o modo `--rapido` pula a estimativa final porque esses rótulos valem só para a execução completa.

**Reprodutibilidade:** semente 42 no sorteio das células e das quadras do recall, semente 7 no bootstrap; inferência do YOLO é determinística; versões travadas em `uv.lock`; pesos `yolov8s-obb.pt` baixados automaticamente pelo ultralytics (v8.3.0). Resultados do OSM mudam com o tempo (o OSM é editado): guardamos a resposta usada em `dados/`.

## Checkpoints (pesos)

Não há treino: usamos `yolov8s-obb.pt` (Ultralytics, v8.3.0, treinado no DOTA). Não é versionado; o `ultralytics` baixa sozinho na primeira execução (ou: `python -m uv run python -c "from ultralytics import YOLO; YOLO('yolov8s-obb.pt')"`). Pode ser colocado em `checkpoints/`.

## Guia de demo (entrevista)

1. `--rapido` mostra o fluxo todo em poucos minutos.
2. Abrir `resultados/revisao_deteccoes_1.jpg` (detecções de maior confiança → quase todas corretas) e `_4.jpg` (baixa confiança → telhados, pistas, helipontos = falsos positivos).
3. Abrir `resultados/revisao_perdidas_osm_*.jpg`: quadras OSM que o detector perdeu — mostram telhados/sombras/prédios inclinados (quadra não visível) e também quadras de saibro nítidas perdidas (falha real do detector).
4. `resultados/fig_validacao_estimativa.png`: precisão × recall por limiar e distribuição bootstrap.

## Metodologia (e por quê)

- **Imagem: Esri World Imagery, zoom 18** (~0,55 m/px; uma quadra ≈ 44×20 px). Sem chave de API; zoom 19 daria 4× mais tiles. *Escolha confirmada com a usuária.*
- **Detector: YOLOv8s-OBB pré-treinado no DOTA.** OBB (caixa rotacionada) combina com quadras giradas. Testes rápidos: `yolov8m/l-obb` deram recall parecido (~42 % vs 40 % do `s` na mesma subamostra de 60, matching a 20 m) a custo 3–5× maior, e ampliar a imagem (imgsz 1536/2048) piorou; mantivemos o `s`. Rodamos em CPU: a GPU não era o gargalo (~10 s por célula).
- **Janelas** de 1024 px com sobreposição de 50 %; **deduplicação** por distância (< 8 m entre centros, fica a de maior confiança).
- **Células:** blocos 8×8 tiles ≈ 1,25 km². **Estratos** pela contagem OSM da célula (0, 1–2, 3+): são 1.041 / 109 / 66 células. Quadras são muito concentradas (bairros/clubes); sortear igual em cada estrato (66+66+66; o estrato 3+ tem só 66 células, então foi amostrado por inteiro — sem erro de amostragem nele) gasta a amostra onde há quadras. *Escolha da usuária: estimador estratificado + bootstrap; a amostra começou com 60 células e foi ampliada para 198 a pedido dela.*
- **Estimador (linguagem de modelos):** dentro de cada estrato, a média de detecções por célula estima a taxa; multiplicamos pelo nº de células do estrato (equivale a um modelo só com intercepto por estrato; poderíamos usar um GLM de Poisson com a contagem OSM como covariável — seria o próximo passo). Depois corrigimos o viés do detector: **N = detecções · precisão / recall**.
- **Intervalo:** bootstrap com 10.000 repetições: reamostra células dentro de cada estrato e sorteia precisão e recall de distribuições Beta (incerteza das duas medidas entra no intervalo).
- **Recall:** para 200 quadras OSM sorteadas, baixamos 4×4 tiles em volta e checamos se há detecção a ≤ 20 m do ponto OSM (o ponto OSM é o centróide do polígono, que pode abranger 2+ quadras; 12 m dava recall 33 %, 20 m dá 36 %, 40 m dá ~40 %).
- **Precisão:** inspecionei visualmente **todas as 122 detecções** com conf ≥ 0,10 nas células amostradas (recortes de 53 m, `revisao_deteccoes_*.jpg`) e rotulei como quadra/não quadra (`rotulos_precisao.csv`). Falsos positivos típicos: telhados, pistas de atletismo, campos de terra, piscina, heliponto.
- **Limiar de confiança = 0,20** (testamos 0,10 a 0,50 e escolhemos o melhor equilíbrio, conforme a autora pediu). Precisão 93 % / recall 36 %. Abaixo (0,10) a precisão cai a 87 % quase sem ganho de recall; acima (0,50) o recall cai a 28 % e a correção aumenta. Testamos de 0,10 a 0,95: não há detecções acima de 0,89. Com 198 células as estimativas ficam estáveis de 0,10 a 0,70 (1.330 → 990); 0,80 → 830 (só 137 detecções brutas, mais ruído; com a amostra antiga de 60 células o valor em 0,80 chegou a 630, abaixo do piso de 662 do OSM — sinal de ruído amostral). Por isso ficamos num limiar baixo. Tabela completa em `resultados/sensibilidade_limiar.csv`.

## Estatística: o que os números permitem afirmar

- **Precisão** 93,2 % (IC 95 % de Wilson: 87–97 %; 89 acertos em 95 detecções) e **recall** 36,1 % (Wilson 30–43 %; 72 de 200 quadras OSM) no limiar 0,20.
- **Tamanho da amostra:** a primeira rodada usou 60 células (só a amostragem dava ±49 %; faltariam ≈ 650 células para ±15 %). A autora pediu ampliar para 198 (66 por faixa, a faixa 3+ por inteiro): a margem relativa só da amostragem caiu para ±30 % (total bruto 443; IC 330–594). Para ±15 % ainda seriam ≈ 780 células. A precisão segue medida nas 122 detecções rotuladas da primeira rodada (amostra aleatória de 60 células)
- Afirmável: a ordem de grandeza é ~1 mil quadras descobertas, bem acima das 662 do OSM. **Não** afirmável: o valor exato, nem comparação entre bairros.
- Contraexemplo: um resumo de busca que diz "26 quadras em SP" reflete anúncios de quadras para locação em um site de reservas — não é um censo e não serve de comparação.

## Hipóteses

1. A imagem Esri z18 mostra as quadras como são hoje (data da imagem desconhecida e variável).
2. O recall medido nas quadras OSM vale para as quadras **não** mapeadas no OSM (pode não valer: quadras mapeadas tendem a ser as mais óbvias; o recall real fora do OSM pode ser menor ⇒ estimativa subestimada).
3. A precisão medida nas células amostradas vale para a cidade toda.
4. Células sorteadas dentro de um estrato representam o estrato (amostra aleatória simples dentro do estrato).
5. Uma detecção ≤ 20 m de um ponto OSM é a mesma quadra.

## Limitações

- **Recall baixo (~36 %) do detector sem fine-tuning**: parte é imagem (quadras sob árvores, em telhado, sombra de prédios inclinados em imagem não ortorretificada), parte é falha real (quadras de saibro nítidas não detectadas). A correção ÷ recall amplifica a incerteza — o intervalo largo é consequência direta.
- Recall medido contra o OSM, que tem erros (posições em telhados, quadras que não existem mais, 1 polígono = várias quadras ou 1 quadra = vários polígonos). Rótulos de precisão feitos por **uma pessoa (eu, o assistente) olhando recortes** — subjetivos, sem dupla checagem; recomenda-se revisão da usuária.
- Amostra de 198 células (de 1.216); o estrato "0 OSM" tem 1.041 células, mas só 9 detecções em 66 células amostradas ⇒ essa parte da estimativa ainda é instável. Os rótulos de precisão não cobrem as detecções das 138 células novas.
- Quadras cortadas na borda das células (≈ erro pequeno e sem viés claro) e células cuja centróide cai fora do município (9 quadras OSM em células de borda ficaram fora da grade).
- Captura-recaptura assume independência OSM × detector (violada: ambos acham melhor quadras nítidas) ⇒ tende a subestimar; por isso é só checagem (~900).
- Dupla contagem em quadras geminadas e contagem de quadras de uso misto (poliesportivas) dependem do detector.
- **Licença/dados:** Esri World Imagery é de uso restrito (estudo/não comercial, com atribuição às fontes da Esri, Maxar, Earthstar etc.); nenhuma imagem é redistribuída no repositório (apenas recortes de evidência). OSM: © colaboradores do OpenStreetMap (ODbL).

## Melhorias futuras

- **Fine-tuning** do YOLO-OBB com quadras OSM como rótulos fracos (polígonos OSM → caixas) para subir o recall — maior ganho esperado.
- Usar zoom 19 ou imagens ortorretificadas oficiais (GeoSampa/Prefeitura) para reduzir inclinação de prédios.
- Mais células (o custo é baixo: ~10 s/célula) e alocação ótima de Neyman; GLM de Poisson/binomial negativo com covariáveis (densidade OSM, renda, uso do solo) em vez de estratos.
- Casar detecções com o polígono OSM (não só o centróide); medir recall também em quadras de uma fonte independente do OSM.
- Dupla rotulagem humana da precisão; teste de recall por tipo de piso (saibro/azul/verde).

## Estrutura

```
1_quadras_tenis_sp.ipynb   notebook que orquestra e discute (saídas salvas)
src/                       módulos pequenos: osm_quadras, geo, imagens, detector, amostragem,
                           validacao, estimativa, figuras, relatorio, pipeline
scripts/executar_notebook.py   executa o notebook
tests/                     pytest rápido (tile↔lat/lon, deduplicação, Wilson, estimador): python -m uv run pytest
dados/                     resposta do OSM e limite do município
resultados/                CSVs, estimativa.json, figuras e grades de recortes (evidências)
cache/  checkpoints/       tiles e pesos (fora do git)
```

O notebook só orquestra: a lógica fica em `src/`, testável e reutilizável pelo `pipeline.py` (execução sem notebook).

## Referências

- XIA, G.-S. et al. DOTA: A Large-scale Dataset for Object Detection in Aerial Images. *CVPR*, 2018. arXiv:1711.10398.
- JOCHER, G.; CHAURASIA, A.; QIU, J. *Ultralytics YOLOv8*. 2023. https://github.com/ultralytics/ultralytics
- OPENSTREETMAP CONTRIBUTORS. *OpenStreetMap* (ODbL). https://www.openstreetmap.org
- ESRI; MAXAR; EARTHSTAR GEOGRAPHICS. *World Imagery*. https://www.arcgis.com
- WILSON, E. B. Probable inference, the law of succession, and statistical inference. *JASA*, 22(158), 1927. doi:10.1080/01621459.1927.10502953
- EFRON, B. Bootstrap methods: another look at the jackknife. *Annals of Statistics*, 7(1), 1979. doi:10.1214/aos/1176344552

## Declaração de uso de IA

Desenvolvido com o apoio do **Claude Code**, assistente de programação com IA, sob a orientação da autora, que tomou as decisões de método (fonte e zoom das imagens, tamanho da amostra, método de extrapolação).
