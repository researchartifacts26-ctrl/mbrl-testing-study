# Framework references

This table lists the studies and implementation references for the seven configurations. [fidelity_index.md](fidelity_index.md) describes each configuration's mechanisms, adaptations, restrictions, unsupported operations and native units.

Full source commits are in [framework_references.csv](framework_references.csv). The table distinguishes recorded commits, inspected author code and implementations based on papers. An inspected reference does not establish which commit an experiment used.

| Framework | Original study | Implementation reference |
|---|---|---|
| AdaStop | [AdaStop: adaptive statistical testing for sound comparisons of Deep RL agents](https://arxiv.org/abs/2306.10882) | [package reference](https://pypi.org/project/adastop/0.1.3/); [additional inspected author source](https://github.com/TimotheeMathieu/adastop/tree/f272065a88e36ba571ce41161232d2d9ec4be3ac) |
| F-Oracle | [Fuzzy Logic Guided Reward Function Variation: An Oracle for Testing Reinforcement Learning Programs](https://arxiv.org/abs/2406.19812) | [QixinWangCpsLab/RL-testing-new](https://github.com/QixinWangCpsLab/RL-testing-new/tree/b8da2cbffb95f2b9e22f7a27fca35dcbadc185a2) |
| CUSUM-RL | [Testing Stationarity and Change Point Detection in Reinforcement Learning](https://arxiv.org/abs/2203.01707) | [limengbinggz/CUSUM-RL](https://github.com/limengbinggz/CUSUM-RL/tree/bb3bdd9fca98b208977e741c282084bc1a9a72f2) |
| DLBT | [Differential Safety Testing of Deep RL Agents Enabled by Automata Learning](https://github.com/mtappler/dlbt-smb-rl) | [mtappler/dlbt-smb-rl](https://github.com/mtappler/dlbt-smb-rl/tree/7d1a01aa72fed46d83d7ce4d655e1e551b3951c4) |
| QD-Testing | [Testing for Fault Diversity in Reinforcement Learning](https://doi.org/10.1145/3644032.3644458) | [QuentinMaz/QD_Based_Testing_RL](https://github.com/QuentinMaz/QD_Based_Testing_RL); [additional inspected author source](https://github.com/QuentinMaz/QD_Based_Testing_RL/tree/a36df9a62b6f3077bbe31aa99b3ec483120b8555) |
| STARLA | [A Search-Based Testing Approach for Deep Reinforcement Learning Agents](https://doi.org/10.1109/TSE.2023.3269804) | [amirhosseinzlf/STARLA](https://github.com/amirhosseinzlf/STARLA/tree/cb6de453e9301647b9ecd61956ea21f4c1d3079c) |
| Indago | [Testing of Deep Reinforcement Learning Agents with Surrogate Models](https://doi.org/10.1145/3631970) | [matteobiagiola/drl-testing-experiments](https://github.com/matteobiagiola/drl-testing-experiments/tree/887bca5f26241dbe60cc10f7883fd46fa5d289a0) |
| AlphaTest | [Testing the Plasticity of Reinforcement Learning Based Systems](https://doi.org/10.1145/3511701) | [testingautomated-usi/rl-plasticity-experiments](https://github.com/testingautomated-usi/rl-plasticity-experiments/tree/69fb22d6cfd604b52294af28e9a9dab1ec5d7c5c) |
| NR-RL | [A study of natural robustness of deep reinforcement learning algorithms towards adversarial perturbations](https://doi.org/10.1016/j.aiopen.2024.08.005) | [super864/Natural-Robustness-RL](https://github.com/super864/Natural-Robustness-RL/tree/e97351595ce3bb324cec4a21d9156ea93ba18184) |
| SBF | [Search-Based Testing of Reinforcement Learning](https://doi.org/10.24963/ijcai.2022/72) | Paper-based reference; no recorded author pin |
| MDPFuzz | [MDPFuzz: Testing Models Solving Markov Decision Processes](https://doi.org/10.1145/3533767.3534388) | [Qi-Pang/MDPFuzz](https://github.com/Qi-Pang/MDPFuzz/tree/61514afa242ed79e73b60840b1fc903d435bd0ee); [independent replication](https://github.com/QuentinMaz/MDPFuzz_Replication/tree/68d717101b3a055f513cee309cb8c2290c4e7d03) |
| pi-Fuzz | [Metamorphic Relations via Relaxations: An Approach to Obtain Oracles for Action-Policy Testing](https://doi.org/10.1145/3533767.3534392) | [Practical-Formal-Methods/pi-fuzz](https://github.com/Practical-Formal-Methods/pi-fuzz/tree/89f597862e9a23fbee18bbcb62d90fbb78310559) |
| GMBT | [Generative Model-Based Testing on Decision-Making Policies](https://doi.org/10.1109/ASE56229.2023.00153) | [lizhuo-1994/mdp_testing](https://github.com/lizhuo-1994/mdp_testing/tree/db3f74fde1f40fe65d9e52f94f041b42ab2debff) |
| CureFuzz | [Curiosity-Driven Testing for Sequential Decision-Making Process](https://doi.org/10.1145/3597503.3639149) | [soarsmu/CureFuzz](https://github.com/soarsmu/CureFuzz/tree/0b9442cea39ceea4519019bc2d5ed27d378c3d0d) |
| RLMutation | [Mutation Testing of Deep Reinforcement Learning Based on Real Faults](https://arxiv.org/abs/2301.05651) | [FlowSs/RLMutation](https://github.com/FlowSs/RLMutation/tree/2acbd105005a01313cbb186c4c007ccdd71dbc6c) |
| FS | [Formal Specification and Testing for Reinforcement Learning](https://doi.org/10.1145/3607835) | Paper-based reference; no recorded author pin; [additional inspected author source](https://github.com/itu-square/symsim/tree/790182ea6a3283a1440253e085d98d78b4b2d375) |
| MDPMorph | [MDPMorph: An MDP-Based Metamorphic Testing Framework for Deep Reinforcement Learning Agents](https://valerio-terragni.github.io/assets/pdf/li-issre-2025.pdf) | Paper-based reference; no recorded author pin; [additional inspected author source](https://github.com/tissten/MDPMorph/tree/350cc853fc2fcca393a2b114dd6b6be57966e89e) |
| μPRL | [μPRL: A Mutation Testing Pipeline for Deep Reinforcement Learning based on Real Faults](https://arxiv.org/abs/2408.15150) | [testingautomated-usi/muPRL](https://github.com/testingautomated-usi/muPRL/tree/3fcf3c5c22b4e6b1cea0a51cf28352cf743ad93d) |

## Environment documentation

The environment class descriptions in OpenAI Gym 0.26.2 cover the tasks, actions, observations and rewards.

| Environment | Official source documentation |
|---|---|
| Taxi | [Gym 0.26.2: Taxi](https://github.com/openai/gym/blob/0.26.2/gym/envs/toy_text/taxi.py#L25) |
| FrozenLake | [Gym 0.26.2: FrozenLake](https://github.com/openai/gym/blob/0.26.2/gym/envs/toy_text/frozen_lake.py#L76) |
| CartPole | [Gym 0.26.2: CartPole](https://github.com/openai/gym/blob/0.26.2/gym/envs/classic_control/cartpole.py#L18) |
| LunarLander | [Gym 0.26.2: LunarLander](https://github.com/openai/gym/blob/0.26.2/gym/envs/box2d/lunar_lander.py#L76) |

## Source distinctions

- MDPFuzz has separate author and independent-replication artifacts. Taxi references the latter; the other configurations specify their own sources. The replicability study is [Policy Testing with MDPFuzz](https://doi.org/10.1145/3650212.3680382).
- GMBT's released-artifact gradient behavior and connected-guidance variants are different implementations. Their scope tables describe these distinctions.
- RLMutation and μPRL use configuration-specific statistical units and populations. Their scope tables specify the implemented pipeline stages; source diagnostic columns alone do not establish complete pipeline execution.
- MDPMorph has separate research-paper, tool-paper and relation-subset references. The listed commit identifies the inspected author source. Taxi has no recorded source commit for this method.
- FS's Scala source is an inspected reference. The Python property procedures and learned-model checks have their own scope. The records do not establish that this repository is the exact 2023 artifact.
- F-Oracle is linked through its preprint and author artifact. SBF has no recorded author-repository commit in the source contracts.
- [AALpy](https://github.com/DES-Lab/AALpy/tree/da5612c31c0c40a62eb371e0997e3b26f71bdbe0) is a separately identified dependency for applicable automata-learning procedures, not a nineteenth testing framework.

## Verification boundary

The source checks cover recorded repository identities, selected implementation files and procedure distinctions documented in the papers and execution records. They do not establish complete algorithmic or numerical equivalence for every framework. Missing results, ineligible native inference and unsupported procedures have separate labels. External repositories have their own licenses. Reference-source downloads used for inspection are not included in this directory.
