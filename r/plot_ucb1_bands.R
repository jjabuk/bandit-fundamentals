# Reads data/ucb1_bands.csv (200 replications per c, from
# scripts/export_ucb1_bands.py) and overlays mean regret with a 10th-90th
# percentile ribbon for all three exploration constants -- same purpose as
# plot_epsilon_bands.R: how much to trust the single run in the grid above.
source("r/common.R")

bands <- read.csv("data/ucb1_bands.csv")
c_levels <- c("c = 0.1", "c = 1.0", "c = 4.0")
bands$c_label <- factor(bands$c_label, levels = c_levels)

c_colours <- c("c = 0.1" = pal$main, "c = 1.0" = pal$mid, "c = 4.0" = pal$accent)

g <- ggplot(bands, aes(t, mean, colour = c_label, fill = c_label)) +
  geom_ribbon(aes(ymin = p10, ymax = p90), alpha = 0.15, colour = NA) +
  geom_line(linewidth = 1) +
  scale_colour_manual(values = c_colours, name = NULL) +
  scale_fill_manual(values = c_colours, name = NULL) +
  labs(
    title = "UCB1 at three exploration constants, 200 replications each — mean regret, 10th-90th pct band",
    subtitle = "Lower c wins on mean at this horizon, but only c=1.0 carries a proven regret bound",
    x = "trial", y = "cumulative regret (€)",
    caption = "bandit-fundamentals."
  )

svglite::svglite("figures/ucb1_bands.svg", width = 9, height = 5)
print(g)
dev.off()
cat("wrote figures/ucb1_bands.svg\n")
