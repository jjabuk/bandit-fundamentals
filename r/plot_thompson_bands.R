# Reads data/thompson_bands.csv (200 replications per prior strength,
# from scripts/export_thompson_bands.py) and overlays mean regret with a
# 10th-90th percentile ribbon for all three priors -- same purpose as
# plot_epsilon_bands.R and plot_ucb1_bands.R.
source("r/common.R")

bands <- read.csv("data/thompson_bands.csv")
prior_levels <- c("Beta(1,1)", "Beta(10,10)", "Beta(50,50)")
bands$prior_label <- factor(bands$prior_label, levels = prior_levels)

prior_colours <- c("Beta(1,1)" = pal$main, "Beta(10,10)" = pal$mid, "Beta(50,50)" = pal$accent)

g <- ggplot(bands, aes(t, mean, colour = prior_label, fill = prior_label)) +
  geom_ribbon(aes(ymin = p10, ymax = p90), alpha = 0.15, colour = NA) +
  geom_line(linewidth = 1) +
  scale_colour_manual(values = prior_colours, name = NULL) +
  scale_fill_manual(values = prior_colours, name = NULL) +
  labs(
    title = "Thompson sampling at three prior strengths, 200 replications each — mean regret, 10th-90th pct band",
    subtitle = "Unlike epsilon or c, there's no sweet spot here: weaker is uniformly better at this horizon",
    x = "trial", y = "cumulative regret (€)",
    caption = "bandit-fundamentals."
  )

svglite::svglite("figures/thompson_bands.svg", width = 9, height = 5)
print(g)
dev.off()
cat("wrote figures/thompson_bands.svg\n")
