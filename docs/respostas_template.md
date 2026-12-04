# Respostas do Template: Relatório Projeto, Modelos Generativos para Imagens

Este documento preenche os campos do `template-relatorio-projeto.pdf` para o projeto DeepCache. O trabalho foi desenvolvido individualmente, com um único autor. Os números desta versão vêm da execução do notebook `notebooks/projeto_deepcache_colab.ipynb` no Google Colab, com GPU Tesla T4, usando os prompts em português listados em `data/prompts_geracao.txt`. Os resultados estão salvos em `results/`.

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
O artigo avalia Stable Diffusion com prompts do PartiPrompts e do MS-COCO 2017, além de LDM no ImageNet. Este projeto usa Text-to-Image com Stable Diffusion 1.5 e 5 prompts em português.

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
- Prompts: 5 prompts oficiais em português para a avaliação final e 3 prompts em português, exclusivos, para a calibração de τ. A lista é embutida no notebook e conferida com `data/prompts_geracao.txt`, quando o arquivo existe.

**Efeito do idioma no CLIP Score.** O encoder de texto do Stable Diffusion 1.5 é o CLIP ViT-L/14 da OpenAI, treinado principalmente com legendas em inglês. Prompts em português são divididos em mais subtokens e se alinham pior ao embedding da imagem, então o CLIP Score absoluto deve cair. O avaliador deste projeto, o CLIP ViT-B/32, também é treinado principalmente em inglês, o que reforça o mesmo efeito. A queda observada é consistente com essa expectativa: o CLIP médio do Stable Diffusion sem cache passou de 0,3477 (prompts em inglês) para 0,3038 (prompts em português). Essa mudança não foi isolada experimentalmente, porque os prompts mudaram ao mesmo tempo que o idioma. Por isso, os valores de CLIP de uma rodada não são comparáveis aos da outra. Dentro desta rodada, as três versões usam os mesmos prompts, então as comparações entre elas continuam válidas.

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
- **Prompts de calibração (exclusivos, em português):** 3 prompts que não aparecem na avaliação final, listados no Bloco 2 do notebook.
- **Critério:** entre os candidatos com queda de CLIP Score de no máximo 0,01 em relação ao Stable Diffusion sem cache nos prompts de calibração, escolhe-se o que economiza mais passos completos. Se nenhum atender, escolhe-se o de menor queda.
- **Avaliação final:** o tau escolhido roda nos 5 prompts oficiais em português, que estão embutidos no notebook com `assert len(OFFICIAL_PROMPTS) == 5`.

**Resultado da calibração** (impresso pelo Bloco 5):

| tau | Passos completos (de 50) | Passos economizados | Latência média (s) | CLIP médio | Queda de CLIP vs. sem cache |
|---:|---:|---:|---:|---:|---:|
| 0,015 | 50,0 | 0,0 | 12,349 | 0,2826 | 0,0000 |
| 0,020 | 50,0 | 0,0 | 10,633 | 0,2826 | 0,0000 |
| 0,030 | 50,0 | 0,0 | 12,324 | 0,2826 | 0,0000 |

Sem cache nos prompts de calibração: CLIP médio 0,2826 e latência média 11,309 s.

**Leitura desse resultado:** nenhum dos três valores de tau economizou passos. Em todos os 50 passos de cada prompt de calibração, a distância relativa L2 ficou acima de 0,030, então o gatilho disparou sempre. Como as três configurações geraram exatamente as mesmas imagens, o critério empatou e o notebook escolheu tau = 0,015 pela ordem da lista. **Essa escolha não tem valor informativo.** A calibração não encontrou nenhum limiar útil dentro da faixa testada.

**Ruído de medição.** As latências da calibração variam entre 10,6 s e 12,3 s, embora as três configurações façam exatamente o mesmo trabalho (50 passos completos). Essa dispersão, de cerca de ±1 s, é ruído do ambiente Colab. Diferenças de até cerca de 5% entre métodos, medidas com 5 prompts, não devem ser lidas como efeito da intervenção.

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

Na grade, a coluna do DeepCache adaptativo é visualmente idêntica à do Stable Diffusion sem cache nos cinco prompts. Essa igualdade é consistente com LPIPS de 0,0000 e CLIP idêntico nos cinco prompts. A causa é o gatilho nunca ter disparado (Seção 3). Por isso, a intervenção adaptativa não preservou detalhes de forma ativa: ela reproduziu o baseline porque não reaproveitou cache.

O DeepCache oficial mantém a cena principal de todos os prompts. As diferenças aparecem em detalhes e, em alguns casos, na composição:

- **Prompt 1 (cidade cyberpunk, em português):** a rua, os letreiros de neon e os rastros de luz estão no mesmo lugar. A diferença está na parte inferior, com reflexos vermelhos horizontais que mudam o aspecto do asfalto.
- **Prompt 2 (filhote de golden retriever com capacete de astronauta):** é a diferença mais forte. Sem cache, o cachorro aparece sem o traje de astronauta. Com o DeepCache oficial, aparece um traje de astronauta sobre o cachorro, com um letreiro vermelho sob ele. Visualmente, a versão oficial segue melhor o prompt, e o CLIP Score do prompt sobe de 0,3597 para 0,3772. O LPIPS deste prompt é o maior da rodada (0,3832), porque a imagem mudou de conteúdo, não só de textura.
- **Prompt 3 (pintura da cabana na floresta):** a floresta ao pôr do sol aparece nas três versões, com a mesma luz e o mesmo enquadramento. Nenhuma das três mostra a cabana descrita no prompt. Essa falha de aderência ao prompt é comum aos três métodos e não foi causada pela intervenção.
- **Prompt 4 (mecanismo de relógio):** a estrutura de engrenagens douradas está presente nas três versões. O arranjo das peças muda na versão oficial, e o CLIP Score sobe de 0,2505 para 0,2795.
- **Prompt 5 (jardim zen):** as três versões são muito parecidas, com a mesma ponte, o mesmo lago e as mesmas árvores. A diferença está em detalhes da vegetação. Não há perda de nitidez visível na escala da grade.

A grade tem 256 px por imagem, então artefatos finos não podem ser avaliados com segurança por ela.

## Métricas e Desempenho

**Resultados por método (médias sobre os 5 prompts, impressos pelo Bloco 7):**

| Método | Latência média (s) | Speedup | Pico de VRAM (MB) | Passos completos executados (de 50) | CLIP Score médio | LPIPS médio vs. sem cache |
|---|---:|---:|---:|---:|---:|---:|
| Stable Diffusion sem cache | 10,631 | 1,00x | 3835,8 | 50 | 0,3038 | 0,0000 |
| DeepCache oficial | 4,629 | 2,30x | 3949,9 | 17 | 0,3163 | 0,1998 |
| DeepCache adaptativo (tau = 0,015) | 11,081 | 0,96x | 3949,9 | 50 | 0,3038 | 0,0000 |

**Notas sobre esses números:**

- O speedup do DeepCache oficial é 2,30x tanto na média quanto na mediana (10,640 s contra 4,631 s). Nesta rodada, nenhum prompt ficou fora dessa faixa, ao contrário da rodada com prompts em inglês, em que o primeiro prompt inflou a média.
- O adaptativo fica em 0,96x na média e 0,96x na mediana. Como ele executa a U-Net completa em todos os passos, não há economia de cálculo a explicar a diferença. Ele fica entre 3% e 8% mais lento que o baseline em cada prompt. Isso é compatível com o custo do callback (cálculo de normas e sincronização da GPU a cada passo), mas o notebook não mede esse custo separadamente.
- Pico de VRAM: o DeepCache usa 114 MB a mais que o baseline (3949,9 MB contra 3835,8 MB, cerca de 3%), por guardar as features do cache.
- CLIP Score é a similaridade de cosseno entre imagem e prompt pelo ViT-B/32 (valores típicos perto de 0,30, não escala de 0 a 100). Como os prompts estão em português, os valores absolutos ficam abaixo dos da rodada em inglês (Seção 2).
- O CLIP médio do DeepCache oficial (0,3163) é maior que o do baseline (0,3038). Em 4 dos 5 prompts, o valor do oficial é igual ou maior que o do baseline, e a maior diferença é +0,029 (prompt 4). Com 5 prompts e uma única seed, essa diferença não deve ser interpretada como melhora real.

**Métricas por prompt:** `results/metricas_resultados.csv`. Os valores abaixo são calculados a partir desse arquivo.

| Prompt | Latência sem cache (s) | Latência oficial (s) | Latência adaptativa (s) | Speedup oficial | Speedup adaptativo | LPIPS oficial | LPIPS adaptativo | CLIP sem cache | CLIP oficial | CLIP adaptativo |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 10,435 | 4,533 | 10,838 | 2,30x | 0,96x | 0,1422 | 0,0000 | 0,3017 | 0,2985 | 0,3017 |
| 2 | 10,572 | 4,604 | 10,926 | 2,30x | 0,97x | 0,3832 | 0,0000 | 0,3597 | 0,3772 | 0,3597 |
| 3 | 10,640 | 4,631 | 11,488 | 2,30x | 0,93x | 0,1539 | 0,0000 | 0,2823 | 0,2978 | 0,2823 |
| 4 | 10,740 | 4,679 | 11,092 | 2,30x | 0,97x | 0,2350 | 0,0000 | 0,2505 | 0,2795 | 0,2505 |
| 5 | 10,767 | 4,701 | 11,060 | 2,29x | 0,97x | 0,0848 | 0,0000 | 0,3248 | 0,3283 | 0,3248 |

Os speedups por prompt são a latência sem cache dividida pela latência do método.

### A hipótese se confirmou?

- [ ] Sim
- [ ] Parcialmente
- [X] Não

**Justificativa curta:** a hipótese do cache adaptativo não se confirmou. Em nenhum dos 50 passos dos prompts de calibração ou dos 5 prompts oficiais o gatilho deixou de disparar, então o adaptativo executou 50 de 50 passos completos, como o baseline. Não há economia de cálculo, e a latência fica levemente acima do baseline (0,96x). O DeepCache oficial confirmou o comportamento esperado, com 17 passos completos e speedup de 2,30x. O custo é a mudança de conteúdo em alguns prompts (LPIPS médio de 0,1998, máximo de 0,3832 no prompt 2).

---

# 5. Diagnóstico de Falhas e Post-Mortem

Não aplicável. O notebook concluiu a execução e gerou todas as saídas. A limitação do experimento, que é o gatilho adaptativo não disparar em nenhum passo, está descrita nas Seções 3 e 4 e não é uma falha de execução.

---

# 6. Conclusão Rápida

**Principal aprendizado prático:** na T4, com prompts em português, o DeepCache oficial reduziu a latência para cerca de 43% do baseline (speedup de 2,30x), com 17 de 50 passos completos e custo visível em alguns prompts (LPIPS médio de 0,20). O gatilho adaptativo, medido pela distância relativa L2 entre latents, não disparou em nenhum passo testado, então não reduziu o cálculo e não pode ser avaliado como acelerador nesta configuração.

**Limitações desta rodada:** 5 prompts e uma única seed, sem intervalo de confiança; sampler LMS no lugar do PLMS do artigo; CLIP Score com avaliador treinado em inglês, o que reduz os valores absolutos; ruído de medição de cerca de ±1 s entre execuções. Os próximos passos de pesquisa dependem de nova calibração do gatilho, com a distância L2 registrada por passo, e de uma faixa de tau bem maior que a testada aqui.
