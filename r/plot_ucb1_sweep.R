# Reads data/ucb1_sweep.csv (15 values of c, log-spaced 0.1-10, 200
# replications each, from scripts/export_ucb1_sweep.py) and plots final
# regret against c on a log x-axis: mean, a 10th-90th pct band, and the
# full min-max range as a lighter outer band -- "zakresy" means both.
source("r/common.R")

sweep <- read.csv("data/ucb1_sweep.csv")

best <- sweep[which.min(sweep$mean), ]

g <- ggplot(sweep, aes(c, mean)) +
  geom_ribbon(aes(ymin = min, ymax = max), fill = pal$main, alpha = 0.10) +
  geom_ribbon(aes(ymin = p10, ymax = p90), fill = pal$main, alpha = 0.25) +
  geom_line(colour = pal$main, linewidth = 1) +
  geom_point(colour = pal$main, size = 1.6) +
  geom_vline(xintercept = 1.0, colour = pal$accent, linetype = "dashed", linewidth = 0.6) +
  annotate("text", x = 1.0, y = max(sweep$max) * 0.97, label = "c = 1.0 (proven bound)",
           colour = pal$accent, hjust = -0.05, size = 3.2) +
  scale_x_log10(breaks = c(0.1, 0.2, 0.5, 1, 2, 5, 10)) +
  labs(
    title = "UCB1: final regret at T=120 across the exploration constant, 200 reps each",
    subtitle = sprintf("Mean bottoms out near c=%.2f (%.0f), not at the edge of the range swept — outer band is min-max, inner is 10th-90th pct",
                        best$c, best$mean),
    x = "exploration constant c (log scale)", y = "final cumulative regret (€)",
    caption = "bandit-fundamentals."
  )

svglite::svglite("figures/ucb1_sweep.svg", width = 9, height = 5.2)
print(g)
dev.off()
cat("wrote figures/ucb1_sweep.svg\n")
