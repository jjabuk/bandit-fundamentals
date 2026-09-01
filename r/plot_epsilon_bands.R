# Reads data/epsilon_bands.csv (200 replications per schedule, from
# scripts/export_epsilon_bands.py) and overlays mean regret with a
# 10th-90th percentile ribbon for all four schedules on one axis --
# the question this answers is "how much should I trust the single run
# in the grid above", and the honest answer is: not entirely. That grid
# happened to show epsilon=0.5 beating epsilon=0.1; averaged over 200
# seeds the ranking flips, because epsilon=0.1's single run there wasn't
# one of its bad draws.
source("r/common.R")

bands <- read.csv("data/epsilon_bands.csv")
eps_levels <- c("ε = 0.1", "ε = 0.5", "ε = 0.9", "ε = 1/t")
bands$eps_label <- factor(bands$eps_label, levels = eps_levels)

eps_colours <- c(
  "ε = 0.1" = pal$main,
  "ε = 0.5" = pal$mid,
  "ε = 0.9" = pal$accent,
  "ε = 1/t" = pal$gold
)

g <- ggplot(bands, aes(t, mean, colour = eps_label, fill = eps_label)) +
  geom_ribbon(aes(ymin = p10, ymax = p90), alpha = 0.15, colour = NA) +
  geom_line(linewidth = 1) +
  scale_colour_manual(values = eps_colours, name = NULL) +
  scale_fill_manual(values = eps_colours, name = NULL) +
  labs(
    title = "Same four schedules, 200 replications each — mean regret, 10th-90th pct band",
    subtitle = "epsilon=1/t has the widest band by far: lowest mean, but the single worst outcome of any schedule here",
    x = "trial", y = "cumulative regret (€)",
    caption = "bandit-fundamentals."
  )

svglite::svglite("figures/epsilon_bands.svg", width = 9, height = 5)
print(g)
dev.off()
cat("wrote figures/epsilon_bands.svg\n")
