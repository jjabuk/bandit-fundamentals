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
