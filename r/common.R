# ---------------------------------------------------------------------------
# Palette and theme
# ---------------------------------------------------------------------------
if (!isTRUE(l10n_info()$`UTF-8`)) {
  for (loc in c("en_US.UTF-8", "C.UTF-8", "pl_PL.UTF-8")) {
    if (suppressWarnings(Sys.setlocale("LC_CTYPE", loc)) != "") break
  }
}

suppressMessages({
  library(ggplot2)
  library(scales)
})

pal <- list(
  ink = "#2b2420", main = "#1d6f78", accent = "#c1440e", gold = "#c99a2e",
  mid = "#a89f91", light = "#ece4d8", grid = "#e6e0d4"
)

my_theme <- function(base_size = 12) {
  theme_minimal(base_size = base_size) +
    theme(
      text = element_text(colour = pal$ink),
      plot.title = element_text(
        face = "bold", size = rel(1.12), hjust = 0,
        margin = margin(b = 3)
      ),
      plot.subtitle = element_text(
        colour = "grey35", size = rel(0.95), hjust = 0,
        margin = margin(b = 10)
      ),
      plot.caption = element_text(
        colour = "grey45", size = rel(0.8), hjust = 0,
        margin = margin(t = 10)
      ),
      plot.title.position = "plot", plot.caption.position = "plot",
      panel.grid.minor = element_blank(),
      panel.grid.major = element_line(colour = pal$grid, linewidth = 0.35),
      axis.title = element_text(colour = "grey25", size = rel(0.92)),
      axis.text = element_text(colour = "grey30"),
      strip.text = element_text(colour = pal$ink, face = "bold", hjust = 0, size = rel(0.95)),
      legend.position = "top", legend.justification = "left",
      plot.margin = margin(6, 12, 6, 6)
    )
}
theme_set(my_theme())

eur <- function(x, dg = 0) {
  paste0("€", format(round(x, dg), big.mark = " ", scientific = FALSE,
                          trim = TRUE, nsmall = dg))
}

# A ramp through the three named accents instead of an unrelated palette
# (viridis, etc.) -- keeps a 5-arm chart in the same retro identity as
# everything else. Ordered low price (cool) to high price (warm).
arm_colours <- function(n) colorRampPalette(c(pal$main, pal$gold, pal$accent))(n)

# ---------------------------------------------------------------------------
# Shared "one row per metric, one column per setting" grid, used by
# plot_evolution.R (epsilon-greedy, UCB1) and plot_thompson_posteriors.R.
# ---------------------------------------------------------------------------
# Short on purpose: rotated as strip.text.y.left, a long label gets its
# closing paren clipped -- worse once patchwork aligns a taller panel's
# left margin to a shorter one above it (plot_thompson_posteriors.R).
metric_levels <- c("price (€)", "revenue (€)", "regret (€)")

to_long_grid <- function(d, group) {
  rbind(
    data.frame(t = d$t, group = group, metric = metric_levels[1], value = d$price),
    data.frame(t = d$t, group = group, metric = metric_levels[2], value = d$revenue),
    data.frame(t = d$t, group = group, metric = metric_levels[3], value = d$cum_regret)
  )
}

# save=FALSE returns the ggplot instead of writing it, for callers that
# want to compose it with something else (patchwork) before saving.
# strip_top=FALSE drops the column header, for the same reason -- a
# panel stacked above this one can carry it instead.
plot_grid <- function(d, group, title, subtitle, caption, out_file,
                       width = 13, save = TRUE, strip_top = TRUE) {
  m <- to_long_grid(d, group)
  m$metric <- factor(m$metric, levels = metric_levels)

  price_panel <- subset(m, metric == metric_levels[1])
  revenue_panel <- subset(m, metric == metric_levels[2])
  regret_panel <- subset(m, metric == metric_levels[3])

  g <- ggplot(m, aes(t, value)) +
    geom_line(data = price_panel, colour = pal$mid, linewidth = 0.5) +
    geom_point(data = price_panel, colour = pal$main, size = 1.1) +
    geom_col(data = revenue_panel, fill = pal$main, width = 0.7) +
    geom_line(data = regret_panel, colour = pal$gold, linewidth = 1) +
    facet_grid(metric ~ group, scales = "free_y", switch = "y") +
    labs(title = title, subtitle = subtitle, x = "trial", y = NULL, caption = caption) +
    theme(strip.placement = "outside")

  if (!strip_top) g <- g + theme(strip.text.x = element_blank())

  if (!save) return(g)

  svglite::svglite(out_file, width = width, height = 6.4)
  print(g)
  dev.off()
  cat("wrote", out_file, "\n")
}
