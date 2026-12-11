# External benchmarking protocols

| Protocol | Data and settings | Timing scope |
| --- | --- | --- |
| Module 29G Graph DiT on A100 | Equal attempts per motif. Frozen CVAE epoch 3 and MLP against Graph DiT epoch 60 with 500 diffusion steps, guidance 2.0, corrected timesteps, batch size 100 | Generation and graph readout, then separately measured chemical screening. Saved totals exclude loading, bank preparation, warm-up, disk I/O and offline training |
| Module 25 REINVENT4 scaling | Equal nominal total calls at each reported budget. REINVENT4 allocates 80% to adaptation and 20% to held-out sampling. Reported settings are recovered from the original configuration and run files | Protocol-specific online wall time. Retain the stage identities when pooling over requests |
| Step 1 REINVENT4 three-seed confirmation | Fixed CVAE and student weights with online stochastic seeds 42–44. Each reported comparison uses 50,000 nominal calls per method per seed | Online protocol wall time, including the online adaptation stage for REINVENT4 |
| Module 30D guidance sensitivity | Same Graph DiT checkpoint. Guidance 0, 1, 2 and 3, with 50 attempts per request and scale | Diagnostic yield from separate runs |

At the common benchmark budget of 2,500 attempts per request, the Graph DiT archive yields 6,737 qualified CVAE–MLP identities and 6,744 qualified Graph DiT identities within requests. Timing denominators can include generation/readout alone or generation/readout plus screening. The archive analysis reports both. Hardware and experiment boundaries matter when interpreting ratios.
