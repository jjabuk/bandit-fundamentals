# Reads data/trajectories.csv (written by scripts/export_trajectories.py)
# and draws one bubble per pull: x = trial, y = price pulled, size =
# revenue earned. A miss earns 0, so it draws as an invisible point --
# what's visible is the pattern of hits.
#
# Oracle: every pull at the same height (it never considers another arm),
# bubbles appearing at roughly the arm's true conversion rate. Random:
# scattered across all five heights with no memory of what happened last
# time -- the floor and the ceiling from tests/test_scaffold.py, seen
# rather than just measured.
source("r/common.R")

traj <- read.csv("data/trajectories.csv")
# trajectories.csv also carries the epsilon-greedy schedules (for
# plot_evolution.R / plot_epsilon_bands.R) -- filter to the two reference
# policies before anything else, or they'd fall through the factor()
# relabelling below as NA and facet_wrap would draw them as a third,
# unlabelled panel.
traj <- subset(traj, policy %in% c("random", "oracle"))
traj$policy <- factor(traj$policy, levels = c("random", "oracle"),
                       labels = c("random (the floor)", "oracle (the ceiling)"))

# Oracle has zero variance in price -- every point would sit on exactly one
# row and stack solid. A small jitter, well under the €2 gap between price
# levels, gives each pull room without letting rows blend into each other.
# Fixed seed: this is a figure, not a simulation, so it has to draw the same
# every time it's rendered.
set.seed(1)
traj$t_j <- traj$t + runif(nrow(traj), -0.3, 0.3)
traj$price_j <- traj$price + runif(nrow(traj), -0.3, 0.3)

hits <- subset(traj, revenue > 0)

g <- ggplot(traj, aes(t_j, price_j)) +
  geom_point(
    data = hits, aes(size = revenue),
    shape = 21, colour = pal$main, fill = pal$main, alpha = 0.45, stroke = 0
  ) +
  geom_point(
    data = subset(traj, revenue == 0),
    shape = 4, size = 1.1, colour = pal$mid, alpha = 0.7
  ) +
  facet_wrap(~policy) +
  scale_radius(range = c(2, 7), name = "revenue when it converts") +
  scale_y_continuous(breaks = unique(traj$price), labels = function(x) paste0("€", x)) +
  labs(
    title = "What the floor and the ceiling actually do, pull by pull",
    subtitle = "Bubble = a conversion, sized by the revenue it earned. × = no conversion that trial",
    x = "trial", y = "price pulled",
    caption = "120 trials each, same environment. Points jittered to de-overlap — read the row, not the exact position. bandit-fundamentals."
  )

svglite::svglite("figures/trajectories.svg", width = 9, height = 4.2)
print(g)
dev.off()
cat("wrote figures/trajectories.svg\n")
