# Reads data/trajectories.csv and draws, separately for each policy, three
# stacked panels over the same trial axis: what it chose, what that pull
# earned, and what it has cost so far against the true optimum. One figure
# per policy -- they don't share an axis here, on purpose, since the point
# is to read each policy's own story top to bottom rather than compare
# positions across panels the way the bubble chart does.
source("r/common.R")

traj <- read.csv("data/trajectories.csv")

metric_levels <- c("price pulled (€)", "revenue this trial (€)", "cumulative regret (€)")

to_long <- function(d) {
  rbind(
    data.frame(t = d$t, metric = metric_levels[1], value = d$price),
    data.frame(t = d$t, metric = metric_levels[2], value = d$revenue),
    data.frame(t = d$t, metric = metric_levels[3], value = d$cum_regret)
  )
}

# free_y on a genuinely constant series (oracle's price and regret never
# move) collapses the panel to a hairline range -- ggplot has no way to
# know 0.0000 apart is "actually zero" versus "just very precise". Anchor
# every panel to the same, sensible range across BOTH policies' figures:
# 0-18 for price and revenue (the environment's own bounds), 0 to random's
# worst regret for the regret panel, so oracle's flat zero and random's
# climbing ramp are visually the same axis even though they're saved to
# two different files.
anchors <- data.frame(
  t = traj$t[1],
  metric = factor(metric_levels, levels = metric_levels),
  value = c(min(traj$price), 0, 0)
)
anchors_hi <- data.frame(
  t = traj$t[1],
  metric = factor(metric_levels, levels = metric_levels),
  value = c(max(traj$price), max(traj$price), max(traj$cum_regret))
)

plot_evolution <- function(policy_name, title, line_colour, out_file) {
  d <- subset(traj, policy == policy_name)
  m <- to_long(d)
  m$metric <- factor(m$metric, levels = metric_levels)

  price_panel <- subset(m, metric == metric_levels[1])
  revenue_panel <- subset(m, metric == metric_levels[2])
  regret_panel <- subset(m, metric == metric_levels[3])

  g <- ggplot(m, aes(t, value)) +
    geom_blank(data = anchors) +
    geom_blank(data = anchors_hi) +
    geom_line(data = price_panel, colour = pal$mid, linewidth = 0.5) +
    geom_point(data = price_panel, colour = pal$main, size = 1.4) +
    geom_col(data = revenue_panel, fill = pal$main, width = 0.7) +
    geom_line(data = regret_panel, colour = line_colour, linewidth = 1) +
    facet_wrap(~metric, ncol = 1, scales = "free_y", strip.position = "left") +
    labs(title = title, x = "trial", y = NULL,
         caption = "bandit-fundamentals.") +
    theme(strip.placement = "outside")

  svglite::svglite(out_file, width = 7.5, height = 6)
  print(g)
  dev.off()
  cat("wrote", out_file, "\n")
}

plot_evolution("random", "Random, trial by trial — no memory, regret climbs like a ramp",
               pal$accent, "figures/random_evolution.svg")
plot_evolution("oracle", "Oracle, trial by trial — always €12, regret stays flat at zero",
               pal$main, "figures/oracle_evolution.svg")

# Three constant exploration rates plus one decaying schedule, same seed,
# side by side instead of one rate charted next to the boundary cases
# (epsilon=0 and epsilon=1) that the tests use -- epsilon=0.1 and
# epsilon=0.9 are both real settings someone might actually pick, not
# edge cases chosen to break the policy.
eps_policies <- c("epsilon_0.1", "epsilon_0.5", "epsilon_0.9", "epsilon_decay")
eps_labels <- c("ε = 0.1", "ε = 0.5", "ε = 0.9", "ε = 1/t")
eps_traj <- subset(traj, policy %in% eps_policies)
eps_traj$eps_label <- factor(eps_traj$policy, levels = eps_policies, labels = eps_labels)

# Reused below for UCB1's exploration-constant grid too -- same shape,
# different grouping column, so it's a parameter rather than baked in.
to_long_grid <- function(d, group) {
  rbind(
    data.frame(t = d$t, group = group, metric = metric_levels[1], value = d$price),
    data.frame(t = d$t, group = group, metric = metric_levels[2], value = d$revenue),
    data.frame(t = d$t, group = group, metric = metric_levels[3], value = d$cum_regret)
  )
}

plot_grid <- function(d, group, title, subtitle, caption, out_file, width = 13) {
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

  svglite::svglite(out_file, width = width, height = 6.4)
  print(g)
  dev.off()
  cat("wrote", out_file, "\n")
}

plot_grid(
  eps_traj, eps_traj$eps_label,
  title = "Epsilon-greedy: three constant rates plus one decaying schedule, same seed",
  subtitle = "Constant epsilon pays exploration tax forever; 1/t can stop paying it, or lock in early — it's a coin flip",
  caption = "Common random numbers across all four runs -- differences are the epsilon schedule, not luck. bandit-fundamentals.",
  out_file = "figures/epsilon_comparison.svg"
)

# UCB1's exploration constant c plays epsilon's role: c=0.1 explores less
# than the proven-safe bound, c=1.0 is the textbook Auer et al. bound,
# c=4.0 explores well past it.
ucb1_policies <- c("ucb1_0.1", "ucb1_1.0", "ucb1_4.0")
ucb1_labels <- c("c = 0.1", "c = 1.0", "c = 4.0")
ucb1_traj <- subset(traj, policy %in% ucb1_policies)
ucb1_traj$c_label <- factor(ucb1_traj$policy, levels = ucb1_policies, labels = ucb1_labels)

plot_grid(
  ucb1_traj, ucb1_traj$c_label,
  title = "UCB1: three exploration constants, same seed",
  subtitle = "c=1.0 is the proven bound; at this horizon a smaller c wins on this seed, at the cost of the guarantee",
  caption = "Common random numbers across all three runs -- differences are c, not luck. bandit-fundamentals.",
  out_file = "figures/ucb1_comparison.svg",
  width = 10
)
