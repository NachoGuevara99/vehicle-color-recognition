# Design documents

Working documents written during the project, in Spanish. They record what is
measured and how, which data is used and why, how the classifier was designed, and
how to run the notebooks.

| Document | Contents |
|---|---|
| [`00_definiciones_operativas.md`](00_definiciones_operativas.md) | Operational definitions: color taxonomy, metrics, data protocol, conventions |
| [`01_datasets.md`](01_datasets.md) | The datasets considered, the role of each one, splitting rules, access and licenses |
| [`02_arquitectura_color.md`](02_arquitectura_color.md) | Design of the custom color CNN: each decision, its reason and the ablation that tests it |
| [`03_notebooks.md`](03_notebooks.md) | What each notebook reads and writes, in what order, and how to rebuild everything from scratch |
| [`plan_fases_proyecto_final.md`](plan_fases_proyecto_final.md) | The original project plan, in eight phases |

## Read them with this in mind

- **The scope changed during the project.** The original plan also counted vehicles at
  an intersection (AI City Challenge data) and included a ResNet18 baseline. Counting
  became optional on 2026-09-21 and was never done; ResNet18 and DINOv3 were never run. The plan is kept
  as written.
- **The taxonomy changed from 10 to 12 colors** on 2026-10-05. Documents 00 and 01
  describe the 10-color version. The 12-color one is described in
  [`../notebooks_v2/01_taxonomia_v2.ipynb`](../notebooks_v2/01_taxonomia_v2.ipynb).
- Some notebooks cite `estado_del_proyecto.md`, the internal project log. It is not
  published; its measured results are summarized in the main README.
