# Respostas do Template: Relatório Projeto, Modelos Generativos para Imagens

Este documento preenche os campos do `template-relatorio-projeto.pdf` para o projeto DeepCache. O trabalho foi desenvolvido individualmente, com um único autor. Os números desta versão vêm da execução do notebook `notebooks/projeto_deepcache_colab.ipynb` no Google Colab, com GPU Tesla T4, e estão salvos em `results/`.

---

## Cabeçalho

- **Estudante (projeto individual):** [Nome Completo]
- **Data:** [DD/MM/AAAA da entrega]
- **Link do Código:** https://github.com/warleyr/deepcache-experiment (branch `resultados-colab`) / [URL do notebook no Google Colab]

---

# 1. Artigo e Código Público Escolhido

## Informações sobre o artigo escolhido

- **Título:** DeepCache: Accelerating Diffusion Models for Free
- **Autores:** Xinyin Ma, Gongfan Fang e Xinchao Wang
- **Ano/Conferência:** CVPR 2024
- **Link arXiv/DOI:** https://openaccess.thecvf.com/content/CVPR2024/html/Ma_DeepCache_Accelerating_Diffusion_Models_for_Free_CVPR_2024_paper.html
- **Código original:** https://github.com/horseee/DeepCache

## Tipo de modelo proposto

- [ ] VAE
- [ ] GAN
- [X] Difusão
- [ ] Outro: [Nome]

## Objetivo do artigo em 2 linhas

DeepCache reduz o custo da inferência iterativa da U-Net em modelos de difusão. Ele reaproveita features de alta resolução que mudam pouco entre passos consecutivos de remoção de ruído, sem retreinar o modelo.
O artigo avalia Stable Diffusion com prompts do PartiPrompts e do MS-COCO 2017, além de LDM no ImageNet. Este projeto usa Text-to-Image com Stable Diffusion 1.5 e 5 prompts oficiais.

---

# 2. Execução da Base Pública

## Ambiente de Execução

- **Plataforma:** [X] Google Colab
- **Acelerador / VRAM:** NVIDIA Tesla T4, 14,56 GB de VRAM total (reportado pelo Bloco 1)
- **Framework e bibliotecas:** Python 3.13.16, PyTorch 2.14.1+cu130, Diffusers 0.43.0, Transformers 5.24.0, Hugging Face Hub 1.33.0, Tokenizers 0.23.3, DeepCache 0.1.1, LPIPS e TorchMetrics.

## Uso do código original

- [ ] Código executou sem problemas.
- [X] Código precisou de ajustes de dependências/caminhos: o notebook embute os 5 prompts oficiais, para rodar sem clonar o repositório, e valida o scheduler antes das medições.
- [ ] Não executou por erro crítico.

**Configuração do experimento:**

- Modelo: `runwayml/stable-diffusion-v1-5`, float16, atenção fatiada (`attention slicing = max`).
- Scheduler: o artigo usa PLMS. O notebook tentou `PNDMScheduler(skip_prk_steps=True)` com 50 passos, mas esse scheduler gerou timesteps duplicados, e a validação trocou para `LMSDiscreteScheduler` com 50 timesteps únicos. **Os resultados deste relatório usam LMS, não PLMS.** LMS é um sampler multipasso linear diferente do PLMS do artigo, então esse é um desvio do protocolo original.
- Guidance 7.5, resolução 512×512, seed 42, mesmos 50 passos para as três versões.
- DeepCache oficial: `DeepCacheSDHelper`, `cache_interval=3`, `cache_branch_id=0`.

**Execução do baseline oficial:**

```python
from DeepCache import DeepCacheSDHelper

helper = DeepCacheSDHelper(pipe=pipe)
helper.set_params(cache_interval=3, cache_branch_id=0)

helper.enable()
try:
    image = pipe(prompt=prompt, num_inference_steps=50, guidance_scale=7.5,
                 generator=torch.Generator('cuda').manual_seed(42)).images[0]
finally:
    helper.disable()
```

Sem cache, o helper permanece desativado. Com `cache_interval=3`, a U-Net completa é calculada nos passos cujo índice é múltiplo de 3, ou seja, 17 de 50 passos. Nos demais, os blocos reutilizam a saída do passo anterior. O notebook confirmou esses 17 passos completos em todos os 5 prompts.

## Uso de pesos

- [X] Checkpoint pré-treinado oficial: `runwayml/stable-diffusion-v1-5`
- [ ] Treinado do zero: não aplicável. Nenhum treinamento foi feito.

---

# 3. Modificação Implementada na Base Pública

## Hipótese da modificação

O intervalo fixo `cache_interval` atualiza o cache no mesmo ritmo para todos os prompts. A hipótese é que o gatilho adaptativo, baseado na mudança real do latent, reaproveita o cache por mais passos quando o latent muda pouco e atualiza com mais frequência quando muda muito. Assim, a qualidade fica próxima do DeepCache oficial e a economia de passos completos aumenta.

## O que foi alterado

- A decisão de atualização do cache do `DeepCacheSDHelper` foi substituída. O método `is_skip_step` original usa um intervalo fixo. A versão adaptativa força o cálculo completo quando `refresh=True` e delega ao método original nos demais passos.
- Em cada fim de passo, um callback calcula a distância relativa L2 entre o latent atual e o último latent recalculado, e define `refresh` para a próxima chamada da U-Net.
- Não se alteram os pesos, o scheduler, o sampler, os prompts, a resolução, o número de passos nem a seed.

## Motivação teórica

O artigo mostra que as features de alta resolução da U-Net mudam pouco entre passos consecutivos. Essa mudança depende do prompt e da etapa do denoising. Medir a variação do latent aproxima o gatilho da dinâmica real da geração, em vez de assumir uma periodicidade fixa.

## Resultado esperado

- Economia de passos completos da U-Net em relação ao DeepCache oficial, com latência menor ou comparável.
- Qualidade próxima ao Stable Diffusion sem cache, medida por CLIP Score e LPIPS.
- Pico de VRAM igual ou menor que o do baseline.
- O teste é positivo se houver redução mensurável de passos ou latência, sem queda relevante de CLIP Score.

## Trecho de Código Modificado (Code Diff)

**Arquivo alterado:** `notebooks/projeto_deepcache_colab.ipynb`, Bloco 4 (`deepcache-adaptive`) e Bloco 5 (`calibracao`).

### Código original (BEFORE): `DeepCacheSDHelper.is_skip_step` no pacote oficial `DeepCache` 0.1.1

```python
def is_skip_step(self, block_i, layer_i, blocktype = "down"):
    self.start_timestep = self.cur_timestep if self.start_timestep is None else self.start_timestep
    cache_interval, cache_layer_id, cache_block_id, skip_mode = \
        self.params['cache_interval'], self.params['cache_layer_id'], self.params['cache_block_id'], self.params['skip_mode']
    if skip_mode == 'uniform':
        if (self.cur_timestep-self.start_timestep) % cache_interval == 0: return False
    if block_i > cache_block_id or blocktype == 'mid':
        return True
    if block_i < cache_block_id: return False
    return layer_i >= cache_layer_id if blocktype == 'down' else layer_i > cache_layer_id
```

A decisão é tomada por `cur_timestep`, o índice do timestep no scheduler. O método é chamado por `wrap_block_forward` em cada bloco e em cada passo.

### Código modificado (AFTER): subclasse adaptativa e callback

```python
class AdaptiveDeepCacheSDHelper(DeepCacheSDHelper):
    def __init__(self, pipe=None, tau=None):
        super().__init__(pipe=pipe)
        self.tau = tau

    def reset_states(self):
        super().reset_states()
        self.refresh = True
        self.ref_latent = None
        self.distances = []
        self.called_steps = set()
        self.full_steps = set()

    def is_skip_step(self, block_i, layer_i, blocktype='down'):
        if self.tau is None:
            skip = super().is_skip_step(block_i, layer_i, blocktype)
        elif self.refresh:
            skip = False
        else:
            skip = super().is_skip_step(block_i, layer_i, blocktype)

        if block_i == 0 and layer_i == 0 and blocktype == 'down':
            self.called_steps.add(self.cur_timestep)
            if not skip:
                self.full_steps.add(self.cur_timestep)
        return skip


def make_adaptive_callback(helper):
    def _on_step_end(pipe, step, timestep, callback_kwargs):
        z = callback_kwargs['latents'].detach().float()
        if helper.ref_latent is None:
            distance = float('inf')
        else:
            distance = (
                torch.linalg.vector_norm(z - helper.ref_latent)
                / (torch.linalg.vector_norm(helper.ref_latent) + 1e-8)
            ).item()
        helper.distances.append(distance)
        helper.refresh = distance > helper.tau
        if helper.refresh:
            helper.ref_latent = z.clone()
        return callback_kwargs
    return _on_step_end
```

Chamada: `kwargs['callback_on_step_end'] = make_adaptive_callback(helper)` e `kwargs['callback_on_step_end_tensor_inputs'] = ['latents']`.

**Explicação da mudança no código (1 linha):** a U-Net só é recalculada por inteiro quando a distância relativa L2 entre latents supera `tau`, e a decisão vale para o passo seguinte.

**Limitação conhecida:** o primeiro passo não tem latent de referência, então o passo 1 também é recalculado por inteiro. A contagem de passos completos inclui esse passo.

## Escolha e calibração do limiar tau

- **Candidatos:** tau ∈ {0,015; 0,020; 0,030}.
- **Prompts de calibração (exclusivos):** 3 prompts que não aparecem na avaliação final, listados no Bloco 2 do notebook.
- **Critério:** entre os candidatos com queda de CLIP Score de no máximo 0,01 em relação ao Stable Diffusion sem cache nos prompts de calibração, escolhe-se o que economiza mais passos completos. Se nenhum atender, escolhe-se o de menor queda.
- **Avaliação final:** o tau escolhido roda nos 5 prompts oficiais de `data/prompts_geracao.txt`, que estão embutidos no notebook com `assert len(OFFICIAL_PROMPTS) == 5`.

**Resultado da calibração** (impresso pelo Bloco 5):

| tau | Passos completos (de 50) | Passos economizados | Latência média (s) | CLIP médio | Queda de CLIP vs. sem cache |
|---:|---:|---:|---:|---:|---:|
| 0,015 | 50,0 | 0,0 | 10,725 | 0,3583 | 0,0000 |
| 0,020 | 50,0 | 0,0 | 10,989 | 0,3583 | 0,0000 |
| 0,030 | 50,0 | 0,0 | 10,970 | 0,3583 | 0,0000 |

Sem cache nos prompts de calibração: CLIP médio 0,3583 e latência média 9,981 s.

**Leitura desse resultado:** nenhum dos três valores de tau economizou passos. Em todos os 50 passos de cada prompt de calibração, a distância relativa L2 ficou acima de 0,030, então o gatilho disparou sempre. Como as três configurações geraram exatamente as mesmas imagens, o critério empatou e o notebook escolheu tau = 0,015 pela ordem da lista. **Essa escolha não tem valor informativo.** A calibração não encontrou nenhum limiar útil dentro da faixa testada.

**tau escolhido para a avaliação final:** 0,015 (escolhido por empate, ver acima).

---

# 4. Resultados Obtidos (Caso de Sucesso)

## Comparativo Visual

| Prompt | Sem Cache (Stable Diffusion) | DeepCache Oficial | DeepCache Adaptativo (tau = 0,015) |
|---|---|---|---|
| 1 | `results/prompt_01_sem_cache.png` | `results/prompt_01_deepcache_oficial.png` | `results/prompt_01_deepcache_adaptativo.png` |
| 2 | `results/prompt_02_sem_cache.png` | `results/prompt_02_deepcache_oficial.png` | `results/prompt_02_deepcache_adaptativo.png` |
| 3 | `results/prompt_03_sem_cache.png` | `results/prompt_03_deepcache_oficial.png` | `results/prompt_03_deepcache_adaptativo.png` |
| 4 | `results/prompt_04_sem_cache.png` | `results/prompt_04_deepcache_oficial.png` | `results/prompt_04_deepcache_adaptativo.png` |
| 5 | `results/prompt_05_sem_cache.png` | `results/prompt_05_deepcache_oficial.png` | `results/prompt_05_deepcache_adaptativo.png` |

**Grade com as 15 imagens:** `results/comparacao_visual.png`. Para o PDF, insira a grade ou as imagens individuais nas colunas correspondentes.

## Análise Visual

Na grade, a coluna do DeepCache adaptativo é visualmente idêntica à do Stable Diffusion sem cache nos cinco prompts. Essa igualdade é consistente com o LPIPS de 0,0000 e com o CLIP idêntico nos cinco prompts. A razão é o gatilho nunca disparar, conforme a Seção 3.

O DeepCache oficial preserva a cena principal, a composição geral e a iluminação em todos os prompts. As diferenças aparecem em detalhes e, em um caso, na composição:

- **Prompt 1 (cidade cyberpunk):** o enquadramento e as luzes são muito próximos. A diferença está em detalhes finos das fachadas e do reflexo na rua.
- **Prompt 2 (golden retriever):** a diferença é a mais forte. O filhote aparece sem o capacete de astronauta, com fundo e postura diferentes. Esse prompt tem a maior queda de CLIP Score (de 0,3515 para 0,3058) e o maior LPIPS (0,2724).
- **Prompt 3 (cabana na floresta):** composição e luz próximas, com pequenas mudanças na neve e nas árvores.
- **Prompt 4 (relógio mecânico):** o conjunto de engrenagens muda de arranjo, mas a estrutura dourada e os detalhes azuis permanecem.
- **Prompt 5 (jardim japonês):** imagem muito próxima. Não se vê perda de nitidez nem ruído adicional na escala da grade.

A grade tem 256 px por imagem, então artefatos finos não podem ser avaliados com segurança a partir dela.

## Métricas e Desempenho

**Resultados por método (médias sobre os 5 prompts, impressos pelo Bloco 7):**

| Método | Latência média (s) | Speedup | Pico de VRAM (MB) | Passos completos executados (de 50) | CLIP Score médio | LPIPS médio vs. sem cache |
|---|---:|---:|---:|---:|---:|---:|
| Stable Diffusion sem cache | 11,994 | 1,00x | 3835,8 | 50 | 0,3477 | 0,0000 |
| DeepCache oficial | 4,674 | 2,57x | 3949,9 | 17 | 0,3433 | 0,1632 |
| DeepCache adaptativo (tau = 0,015) | 10,865 | 1,10x | 3949,9 | 50 | 0,3477 | 0,0000 |

**Notas sobre esses números:**

- O speedup de 2,57x do DeepCache oficial é uma média. A mediana das latências dá 2,27x (10,578 s contra 4,665 s). A diferença vem do primeiro prompt, cujo baseline levou 14,909 s, mais que os outros.
- O speedup de 1,10x do adaptativo também depende desse mesmo outlier. Pela mediana, o adaptativo fica em 0,97x (10,578 s contra 10,886 s). Como o adaptativo executa a U-Net completa em todos os passos, ele não tem economia de cálculo a explicar esse número. A diferença de cerca de 3% a 4% em relação ao baseline, nos prompts 2 a 5, é compatível com o custo do callback (cálculo de normas e sincronização a cada passo), mas o notebook não mede isso separadamente.
- Pico de VRAM: o DeepCache usa 114 MB a mais que o baseline (3949,9 MB contra 3835,8 MB, cerca de 3%), por guardar as features do cache.
- CLIP Score é a similaridade de cosseno entre imagem e prompt pelo ViT-B/32 (valores típicos perto de 0,35, não escala de 0 a 100).

**Métricas por prompt:** `results/metricas_resultados.csv`. Os valores abaixo são calculados a partir desse arquivo.

| Prompt | Latência sem cache (s) | Latência oficial (s) | Latência adaptativa (s) | Speedup oficial | Speedup adaptativo | LPIPS oficial | LPIPS adaptativo | CLIP sem cache | CLIP oficial | CLIP adaptativo |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 14,910 | 4,612 | 10,689 | 3,23x | 1,39x | 0,1249 | 0,0000 | 0,3117 | 0,3218 | 0,3117 |
| 2 | 10,578 | 4,716 | 11,001 | 2,24x | 0,96x | 0,2724 | 0,0000 | 0,3515 | 0,3058 | 0,3515 |
| 3 | 13,524 | 4,716 | 10,886 | 2,87x | 1,24x | 0,1047 | 0,0000 | 0,3668 | 0,3757 | 0,3668 |
| 4 | 10,465 | 4,663 | 10,856 | 2,24x | 0,96x | 0,1965 | 0,0000 | 0,3753 | 0,3805 | 0,3753 |
| 5 | 10,491 | 4,665 | 10,893 | 2,25x | 0,96x | 0,1177 | 0,0000 | 0,3334 | 0,3330 | 0,3334 |

Os speedups por prompt foram calculados como latência sem cache dividida pela latência do método. O CLIP do adaptativo é igual ao do baseline nos cinco prompts.

### A hipótese se confirmou?

- [ ] Sim
- [ ] Parcialmente
- [X] Não

**Justificativa curta:** a hipótese do cache adaptativo não se confirmou. Em nenhum dos 50 passos dos prompts de calibração ou dos 5 prompts oficiais o gatilho deixou de disparar, então o adaptativo executou 50 de 50 passos completos, como o baseline. Não há economia de cálculo, e a latência fica levemente acima do baseline. O DeepCache oficial confirmou o comportamento esperado, com 17 passos completos, speedup de 2,57x na média e queda de CLIP Score de 0,0044 (0,3477 para 0,3433). Esse ganho tem custo visual, principalmente no prompt 2, com LPIPS médio de 0,163.

---

# 5. Diagnóstico de Falhas e Post-Mortem

Não aplicável. O notebook concluiu a execução e gerou todas as saídas. Uma limitação do experimento, não uma falha de execução, está descrita nas Seções 3 e 4: o gatilho adaptativo não disparou em nenhum passo, com os três valores de tau testados.

---

# 6. Conclusão Rápida

**Principal aprendizado prático:** o DeepCache oficial reduziu a latência para cerca de 40% do baseline na T4, com 17 de 50 passos completos e queda pequena de CLIP Score, mas com diferenças visíveis em alguns prompts. O limiar adaptativo, medido por distância relativa L2 entre latents, nunca ficou abaixo de 0,015 nem de 0,030 nos passos testados, então não economizou nenhum passo; a intervenção precisa de outra calibração ou de outro sinal de decisão antes de ser avaliada como acelerador.
