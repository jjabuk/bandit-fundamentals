# Stacks a row of final-state Beta posterior densities on top of the
# same three-panel grid (price/revenue/regret) plot_evolution.R draws for
# epsilon-greedy and UCB1 -- built here instead of there because the
# density row shares no axis with the trial-based rows below it and
# needs patchwork to combine, not another facet.
source("r/common.R")
suppressMessages(library(patchwork))

traj <- read.csv("data/trajectories.csv")
post <- read.csv("data/thompson_posteriors.csv")

prior_strengths <- c(1, 10, 50)
prior_levels <- c("Beta(1,1)", "Beta(10,10)", "Beta(50,50)")

thompson_policies <- paste0("thompson_", prior_strengths)
thompson_traj <- subset(traj, policy %in% thompson_policies)
thompson_traj$prior_label <- factor(thompson_traj$policy, levels = thompson_policies, labels = prior_levels)

post$prior_label <- factor(paste0("thompson_", post$prior_strength),
                            levels = thompson_policies, labels = prior_levels)
post$price_label <- factor(paste0("€", post$price), levels = paste0("€", sort(unique(post$price))))

# Beta density curves need their own x grid (believed conversion
# probability, not trial) -- one row per (prior, price, x) triple.
x_grid <- seq(0.001, 0.999, length.out = 400)
density_rows <- do.call(rbind, lapply(seq_len(nrow(post)), function(i) {
  row <- post[i, ]
  data.frame(
    prior_label = row$prior_label, price_label = row$price_label,
    x = x_grid, density = dbeta(x_grid, row$alpha, row$beta)
  )
}))

n_arms <- length(unique(post$price_label))
price_colours <- setNames(arm_colours(n_arms), levels(post$price_label))

density_plot <- ggplot(density_rows, aes(x, density, colour = price_label)) +
  geom_line(linewidth = 0.9) +
  facet_wrap(~prior_label, nrow = 1) +
  scale_colour_manual(values = price_colours, name = "price") +
  scale_x_continuous(labels = scales::label_percent(accuracy = 1)) +
  labs(
    title = "Thompson sampling: what each prior believes at trial 120, and what it then does",
    subtitle = "Top: posterior over conversion rate per arm. Bottom: the run those beliefs produced.",
    x = "believed conversion rate", y = "density"
  ) +
  theme(strip.text.x = element_blank())

grid_plot <- plot_grid(
  thompson_traj, thompson_traj$prior_label,
  title = NULL, subtitle = NULL,
  caption = "Common random numbers across all three runs -- differences are the prior, not luck. bandit-fundamentals.",
  out_file = NULL, save = FALSE, strip_top = TRUE
)

combined <- density_plot / grid_plot + patchwork::plot_layout(heights = c(1, 2.4))

svglite::svglite("figures/thompson_comparison.svg", width = 10, height = 8.6)
print(combined)
dev.off()
cat("wrote figures/thompson_comparison.svg\n")
