# Reads data/environment.csv (written by scripts/export_environment.py) and
# draws the one picture the whole toy problem rests on: conversion falls
# smoothly with price, but revenue does not peak where conversion is
# highest. The ring marks the true optimum -- same convention as the
# best-price-per-band figure in the pricing-bandit book.
source("r/common.R")

env <- read.csv("data/environment.csv")
env$price_label <- factor(paste0("€", env$price), levels = paste0("€", env$price))
best <- env[env$is_best == 1, ]

m <- data.frame(
  price = rep(env$price, 2),
  price_label = rep(env$price_label, 2),
  variable = rep(c("conversion rate", "revenue"), each = nrow(env)),
  value = c(env$conversion, env$revenue)
)
best_m <- data.frame(
  price_label = rep(best$price_label, 2),
  variable = c("conversion rate", "revenue"),
  value = c(best$conversion, best$revenue)
)
m$variable <- factor(m$variable, levels = c("conversion rate", "revenue"))
best_m$variable <- factor(best_m$variable, levels = c("conversion rate", "revenue"))

g <- ggplot(m, aes(price_label, value, group = variable)) +
  geom_line(colour = pal$main, linewidth = 0.9) +
  geom_point(colour = pal$main, size = 2.4) +
  geom_point(
    data = best_m, aes(price_label, value),
    shape = 21, size = 6, colour = pal$accent, fill = NA, stroke = 1.2
  ) +
  facet_wrap(~variable, scales = "free_y") +
  labs(
    title = "The highest-converting price is not the best arm",
    subtitle = "€12 converts less than €10, but earns more — the ring marks the true optimum",
    x = "price", y = NULL,
    caption = "Conversion rate and revenue (price × conversion) for a five-arm pricing bandit. bandit-fundamentals."
  ) +
  theme(panel.spacing = unit(1.4, "lines"))

svglite::svglite("figures/conversion_curve.svg", width = 9, height = 3.8)
print(g)
dev.off()
cat("wrote figures/conversion_curve.svg\n")
