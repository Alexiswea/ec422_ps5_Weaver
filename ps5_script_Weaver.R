install.packages(c("glmnet", "ranger", "xgboost", "pROC", "fredr"))

library(tidyverse)
library(fpp3)
library(glmnet)
library(ranger)
library(xgboost)
library(fredr)
library(pROC)

#2.1a
fm <- read_csv("data/fredmd_transformed.csv", show_col_types = FALSE)
dim(fm)

fm_u <- fm |>
  mutate(y_next = lead(UNRATE)) |>     # next month's change in the unemployment rate
  filter(!is.na(y_next))

X <- fm_u |> select(-date, -y_next) |> as.matrix()   # predictors: all series this month
y <- fm_u$y_next                                     # target: next month's change

train <- fm_u$date < as.Date("1979-12-01")                                     # 1960-1979
val   <- fm_u$date >= as.Date("1979-12-01") & fm_u$date < as.Date("1989-12-01") # 1980-1989

X_train <- X[train, ]
y_train <- y[train] 
X_val   <- X[val, ]
y_val   <- y[val]

#2.1b
mean(y_train)
mean(y_val)
#Yes, both means are close to zero

#2.1c
grid <- 10^seq(2, -3, length.out = 60)

fit_lasso <- glmnet(X_train, y_train, alpha = 1, lambda = grid)
fit_ridge <- glmnet(X_train, y_train, alpha = 0, lambda = grid)

validation <- bind_rows(
  tibble(method = "Lasso", lambda = grid,
         rmse = sqrt(colMeans((y_val - predict(fit_lasso, X_val))^2))),
  tibble(method = "Ridge", lambda = grid,
         rmse = sqrt(colMeans((y_val - predict(fit_ridge, X_val))^2))))

ggplot(validation, aes(lambda, rmse, color = method)) +
  geom_line() +
  scale_x_log10() +
  labs(title = "Validation RMSE, 1980-1989",
       x = "lambda (log scale)", y = "RMSE", color = NULL) +
  theme_minimal()

lam_lasso <- grid[which.min(validation$rmse[validation$method == "Lasso"])]
lam_ridge <- grid[which.min(validation$rmse[validation$method == "Ridge"])]
c(lasso = lam_lasso, ridge = lam_ridge)
#Chosen λ: lasso ≈ 0.0126, ridge ≈ 0.287.
#When λ is high, there is a lot of coefficient shrinkage towards 0 and hence there is prediction of a constant only which results in underfitting. RMSE = 0.207. When λ is low, then there is minimal shrinkage resulting in an overfitting problem due to high noise in the multiple predictors. RMSE = 0.204 lasso, 0.224 ridge. The selected value for λ lies at the bottom of the U-curve.

#2.3
first <- fm_u$date < as.Date("1989-12-01")
b <- coef(glmnet(X[first, ], y[first], alpha = 1, lambda = grid), s = lam_lasso)

kept <- tibble(series = rownames(b), beta = b[, 1]) |>
  filter(series != "(Intercept)", beta != 0) |>
  arrange(desc(abs(beta)))

kept
nrow(kept)
#The lasso technique retains 19 out of the 121 variables. The most important are USTPU, NDMANEMP, IPMAT, HOUSTW, and CUSR0000SAS (refer to the appendix PDF file for the full names and transformations used, as I cannot open the PDF). The first four variables have negative signs, and that is quite logical since higher production, employment, or house activity is associated with lower growth in unemployment. The positive sign of the services CPI is somewhat confusing, although the estimate is small. UNRATE was not retained.

#2.4
origins <- which(fm_u$date >= as.Date("1989-12-01"))
own <- X[, "UNRATE"]           # this month's change in unemployment, for the AR(1)

e_ar <- e_ridge <- e_lasso <- n_kept <- numeric(length(origins))
for (j in seq_along(origins)) {
  T <- origins[j]
  tr <- 1:(T - 1)               # rows in this training sample
  e_ar[j] <- y[T] - sum(coef(lm(y[tr] ~ own[tr])) * c(1, own[T]))
  f_r <- glmnet(X[tr, ], y[tr], alpha = 0, lambda = grid)
  f_l <- glmnet(X[tr, ], y[tr], alpha = 1, lambda = grid)
  e_ridge[j] <- y[T] - predict(f_r, X[T, ], s = lam_ridge)
  e_lasso[j] <- y[T] - predict(f_l, X[T, ], s = lam_lasso)
  n_kept[j] <- sum(coef(f_l, s = lam_lasso)[-1] != 0)
}

unrate_results <- tibble(
  Model = c("AR(1)", "Ridge", "Lasso"),
  RMSE = sqrt(c(mean(e_ar^2), mean(e_ridge^2), mean(e_lasso^2))),
  MAE = c(mean(abs(e_ar)), mean(abs(e_ridge)), mean(abs(e_lasso))))
unrate_results
#2.4a
#There are 360 forecasts for one month ahead of horse racing. The lasso forecast is the best one (0.136 vs. 0.152 for the AR(1) model and 0.144 for ridge) with lower RMSE by 10.5%.

#2.4b
forecast::dm.test(e_ar, e_lasso, h = 1, power = 2)
#

#2.4c
library(ggplot2)

ggplot(data.frame(date = fm_u$date[origins], n_kept = n_kept),
       aes(date, n_kept)) +
  geom_line() +
  labs(x = NULL, y = "Series kept by lasso",
       title = "Number of predictors kept over time")
#Yes, sort of. The lasso picks 15 to 24 out of 121 series on average per training sample, typically 16 to 19. The maximum of around 24 is attained during the late 1990s, while the number decreases to 15 to 16 after 2010. Therefore, the complexity of the lasso is quite stable, showing only small variations without any spikes over time. However, it does not imply that the same series are always selected; the predictors may vary.

#2.5
penalized_race <- function(target) {
  d <- fm |> mutate(y_next = lead(.data[[target]])) |> filter(!is.na(y_next))
  X <- d |> select(-date, -y_next) |> as.matrix()
  y <- d$y_next
  own <- X[, target]
  train <- d$date < as.Date("1979-12-01")
  val   <- d$date >= as.Date("1979-12-01") & d$date < as.Date("1989-12-01")
  lam <- c(ridge = 0, lasso = 1) |>            # choose lambda on the validation sample
    map_dbl(function(a) {
      f <- glmnet(X[train, ], y[train], alpha = a, lambda = grid)
      grid[which.min(colMeans((y[val] - predict(f, X[val, ]))^2))]
    })
  origins <- which(d$date >= as.Date("1989-12-01"))
  e_ar <- e_ridge <- e_lasso <- numeric(length(origins))
  for (j in seq_along(origins)) {
    T <- origins[j]
    tr <- 1:(T - 1)
    e_ar[j] <- y[T] - sum(coef(lm(y[tr] ~ own[tr])) * c(1, own[T]))
    f_r <- glmnet(X[tr, ], y[tr], alpha = 0, lambda = grid)
    f_l <- glmnet(X[tr, ], y[tr], alpha = 1, lambda = grid)
    e_ridge[j] <- y[T] - predict(f_r, X[T, ], s = lam["ridge"])
    e_lasso[j] <- y[T] - predict(f_l, X[T, ], s = lam["lasso"])
  }
  tibble(target,
         RMSE_AR = sqrt(mean(e_ar^2)),
         RMSE_ridge = sqrt(mean(e_ridge^2)),
         RMSE_lasso = sqrt(mean(e_lasso^2)))
}

penalized_race("UNRATE")    # should match your results in 2.4
penalized_race("HOUST")
#lasso (0.0761) is effectively indistinguishable from the AR(1) (0.0765), while ridge regression is considerably worse (0.102, or about 33% higher RMSE). In the case of the unemployment rate, ridge outperformed AR(1).
#HOUST starts is a sparse problem, meaning that virtually all the predictive information is contained in one predictor: the value of HOUST in the current month. The AR(1) model puts no penalty on estimating that coefficient, and the lasso regression can leave it relatively undistorted and set all other coefficients to zero. This cannot be done by ridge regression, which shrinks each coefficient towards zero, thereby reducing the effect of the crucial parameter and increasing the effect of many useless series. The change in the unemployment rate resembles a dense problem, in which many series carry some information.

#3.1
elec <- vic_elec |>
  index_by(Date = as_date(Time)) |>
  summarise(Peak = max(Demand) / 1e3,          # peak half-hourly demand (GW)
            Temp = max(Temperature),           # daily max temperature (C)
            Holiday = any(Holiday)) |>
  mutate(Day = wday(Date, label = TRUE),       # day of the week
         Lag1 = lag(Peak, 1),                  # yesterday's peak
         Lag7 = lag(Peak, 7),                  # peak one week ago
         TempLag1 = lag(Temp, 1)) |>           # yesterday's max temperature
  filter(!is.na(Lag7)) |>
  as_tibble()

#3.1b
library(ggplot2)

ggplot(elec, aes(Temp, Peak)) +
  geom_point(alpha = 0.6) +
  labs(title = "Peak electricity demand vs. temperature",
       x = "Temperature", y = "Peak demand")
#There is a non-linear relationship that is U-shaped. The peak demand declines as temperature increases from 10 up to 20-22°, then bottoms out at 4-5 and increases progressively from about 25°, peaking at 8-9 at higher temperatures. There is a wider variability at higher temperatures as well.
#This is due to the necessity to heat or cool the building. People need to heat their buildings in cold weather, to use air-conditioning in hot weather, and neither at moderate temperatures, which leads to lower demand there. The increased variability on hot days can be explained by some additional factors like humidity, time of the day and the number of people at home, because they have an impact on the cooling load. Therefore, the U-shape will lead to bad performance of the linear model, thus it should have the non-linear part Temp^2.

#3.2
features <- c("Day", "Holiday", "Temp", "Lag1", "Lag7")

fit_xgb <- function(d, depth, eta, rounds) {
  xgboost(x = d[features], y = d$Peak, nrounds = rounds, max_depth = depth,
          learning_rate = eta, nthreads = 1, seed = 422)
}

tr <- filter(elec, year(Date) == 2012)
va <- filter(elec, year(Date) == 2013)

xgb_grid <- expand_grid(depth = c(2, 4, 6), eta = c(0.05, 0.3), rounds = c(100, 500))
xgb_grid$val_rmse <- NA
for (i in 1:nrow(xgb_grid)) {
  m <- fit_xgb(tr, xgb_grid$depth[i], xgb_grid$eta[i], xgb_grid$rounds[i])
  xgb_grid$val_rmse[i] <- sqrt(mean((va$Peak - predict(m, va[features]))^2))
}
xgb_grid <- arrange(xgb_grid, val_rmse)
xgb_grid
best <- xgb_grid[1, ]
#The program goes through 12 iterations (3 depths x 2 learning rates x 2 number of rounds). The program opts for depth 2, eta 0.3, 100 rounds that yield the lowest validation RMSE of 0.315. Trees that are deeper do not work well: the RMSE is 0.315 for depth 2, 0.342 for depth 4, and 0.363 for depth 6. Deeper trees overfit the training dataset, while shallower trees work better for a smooth correlation.


#3.3a
test_dates <- elec$Date[year(elec$Date) == 2014]
refit_dates <- test_dates[seq(1, length(test_dates), by = 28)]

elec_fc <- NULL
for (k in seq_along(refit_dates)) {
  start <- refit_dates[k]
  end <- if (k < length(refit_dates)) refit_dates[k + 1] - 1 else max(elec$Date)
  train <- filter(elec, Date < start)
  test <- filter(elec, Date >= start, Date <= end)
  m_lin  <- lm(Peak ~ Day + Holiday + Temp + Lag1 + Lag7, data = train)
  m_quad <- lm(Peak ~ Day + Holiday + Temp + I(Temp^2) + Lag1 + Lag7, data = train)
  m_rf   <- ranger(Peak ~ Day + Holiday + Temp + Lag1 + Lag7, data = train, seed = 422)
  m_xgb  <- fit_xgb(train, best$depth, best$eta, best$rounds)
  elec_fc <- bind_rows(elec_fc, tibble(
    Date = test$Date, Actual = test$Peak,
    srw = test$Lag7,
    linear = predict(m_lin, test),
    quadratic = predict(m_quad, test),
    forest = predict(m_rf, test)$predictions,
    boosting = predict(m_xgb, test[features])))
}

elec_accuracy <- function(fc) {
  fc |>
    pivot_longer(-c(Date, Actual), names_to = "Model", values_to = "Forecast") |>
    group_by(Model) |>
    summarise(RMSE = sqrt(mean((Actual - Forecast)^2)),
              MAE = mean(abs(Actual - Forecast))) |>
    arrange(RMSE)
}
elec_accuracy(elec_fc)
#In both cases, the worst performing model is the SRW, followed by linear regression. Quadratic, boosting, and forests are comparable in performance, with quadratic being the best among them. The only difference is in the winner. For the total demand per day, quadratic regression is the best model (RMSE 7.90), while boosting follows close (8.07), and forests are far below (9.67). For peak demand, the best model is boosting (0.318 RMSE), and forests follow close behind quadratic (0.337).
#No matter the case, most of the performance is gained using the simple quadratic in temperature, while the sophisticated ML models contribute very little to it. The relation between temperature and demand is low-dimensional and smooth, and hence the simple quadratic can capture it.


#3.3b
max(elec$Peak[year(elec$Date) <= 2013])
elec_fc |> filter(Actual > max(elec$Peak[year(elec$Date) <= 2013]))
#During these peak periods, the forest (around 7.7 to 8.1) and boosting (around 8.2 to 8.7) models underestimate the peak demand (9.1 to 9.4), and the quadratic is right for the first and the last day, but it overestimates the next three. The trees predict average values from previous days' values inside a leaf, and so they cannot predict beyond the highest values of previous demands in training, but the smooth curve of the quadratic can extrapolate. Why does it matter to the grid operator?

#3.4
features2 <- c(features, "TempLag1")       # add yesterday's temperature

elec_fc2 <- NULL
for (k in seq_along(refit_dates)) {
  start <- refit_dates[k]
  end <- if (k < length(refit_dates)) refit_dates[k + 1] - 1 else max(elec$Date)
  train <- filter(elec, Date < start)
  test <- filter(elec, Date >= start, Date <= end)
  m_quad2 <- lm(Peak ~ Day + Holiday + Temp + I(Temp^2) + TempLag1 + I(TempLag1^2) +
                  Lag1 + Lag7, data = train)
  m_xgb2 <- xgboost(x = train[features2], y = train$Peak, nrounds = best$rounds,
                    max_depth = best$depth, learning_rate = best$eta,
                    nthreads = 1, seed = 422)
  elec_fc2 <- bind_rows(elec_fc2, tibble(
    Date = test$Date, Actual = test$Peak,
    quadratic_templag = predict(m_quad2, test),
    boosting_templag = predict(m_xgb2, test[features2])))
}
elec_accuracy(elec_fc2)
#Incorporation of yesterday’s maximum temperature (TempLag1) reduces the quadratic’s RMSE from 0.337 to 0.272, 19% and boosting’s from 0.318 to 0.300, 6%. Now the quadratic model has the lowest error (0.272 against 0.300) and hence is the best model.
#While the new variable helped the simple model more than the complex model, it made the simple model the best. Demand is based on the total heat accumulated during many days and the new variable represents this relationship better compared to a more complex algorithm which tries to fit the features. Creation of features is important compared to selecting a more complex algorithm.


#4.1a
fredr_set_key("19953119ab28237be5268456d29a1e18")
ids <- c("USREC", "GS10", "TB3MS", "UNRATE")
rec_raw <- map(ids, \(id) fredr(series_id = id) |>
                 select(date, value) |>
                 rename(!!id := value)) |>
  reduce(inner_join, by = "date")
write_csv(rec_raw, "data/recession_data.csv")

rec_raw <- read_csv("data/recession_data.csv", show_col_types = FALSE)

#4.2
rec_race <- function(h) {
  d <- rec_raw |>
    mutate(term = GS10 - TB3MS,                    # term spread
           dunemp = UNRATE - lag(UNRATE, 3),       # 3-month change in unemployment
           rec_h = lead(USREC, h)) |>              # recession h months later
    filter(date >= as.Date("1954-01-01"),
           date <= as.Date("2024-12-01") - months(h))
  first <- which(d$date == as.Date("1979-12-01"))
  out <- NULL
  for (o in first:nrow(d)) {
    train <- d[1:(o - h), ]                        # outcomes known by month o
    m_term <- glm(rec_h ~ term, family = binomial, data = train)
    m_unemp <- glm(rec_h ~ dunemp, family = binomial, data = train)
    m_both <- glm(rec_h ~ term + dunemp, family = binomial, data = train)
    m_rf <- ranger(factor(rec_h) ~ term + dunemp, data = train,
                   probability = TRUE, num.trees = 500)
    out <- bind_rows(out, tibble(
      origin = d$date[o],
      target = d$date[o] + months(h),
      y = d$rec_h[o],
      bench = mean(train$rec_h),
      logit_term = predict(m_term, d[o, ], type = "response"),
      logit_unemp = predict(m_unemp, d[o, ], type = "response"),
      logit_both = predict(m_both, d[o, ], type = "response"),
      forest = predict(m_rf, d[o, ])$predictions[, "1"]))
  }
  out
}


set.seed(422)
rec_fc_3 <- rec_race(3)
set.seed(422)
rec_fc_12 <- rec_race(12)
saveRDS(rec_fc_3, "results/rec_fc_3.rds")
saveRDS(rec_fc_12, "results/rec_fc_12.rds")

#4.3
score <- function(fc) {
  fc |>
    pivot_longer(bench:forest, names_to = "Model", values_to = "p") |>
    group_by(Model) |>
    summarise(Brier = mean((y - p)^2),
              AUC = as.numeric(auc(y, p, quiet = TRUE)))
}
score(rec_fc_3)
score(rec_fc_12)

#4.3a
#When h = 3, the unemployment-based logit is superior (Brier = 0.0819); when h = 12, the term-spread logit is superior (0.0843). None of these models outperforms the benchmark on both horizons, although the model with both variables does (0.0853 and 0.0861).
#The changing optimal variable is due to unemployment being a coincident indicator which increases after a recession has begun. The term-spread is a leading indicator since the inverted yield curve is indicative of tight monetary conditions and a future slowdown a year prior to recessions.

#4.3b
#The random forest will never be the best model. With h = 3, it has a Brier score (0.0917) and an AUC (0.823) that are inferior to both the logit for unemployment (0.0819, 0.884) and the combined logit (0.0853), and with h = 12, it is worse than the term spread logit (0.0937 versus 0.0843), and even slightly inferior to the benchmark (0.0924).
#There are fewer than eight recessions in our sample since 1960, and recession months appear in long blocks, so there are very few independent episodes to work with. The more flexible random forest model may overfit to this limited number of episodes while fitting some idiosyncrasies of them and failing to generalize, whereas the logit has only a few parameters and a simple monotonic relationship between the regressor and the probability of recession.

#4.4a
rec_fc_3 |>
  ggplot(aes(target)) +
  geom_area(aes(y = y), fill = "grey85") +
  geom_line(aes(y = logit_unemp), color = "#D55E00") +
  labs(title = "Probability of Recession in Three Months, Logit with Unemployment Change",
       x = "Month being forecast", y = "Probability") +
  theme_minimal()
#The forecast tends to increase when the recession is already underway. During 1980, 1981-82, 2001, and 2007-09, the probability remains at around 0.10-0.15 until the beginning of the recession, rising throughout its course. However, the probability often increases late into (2009) or even after (1991, 2020) the recession, reaching 1.0 after only the start of the brief 2020 recession. The only true signal in advance of a recession is a slight increase right before some recessions, although this is difficult to distinguish from random fluctuations.
#As expected, this is the nature of a forecast based on employment, since it is a coincident indicator that only increases after a recession has started. As a policymaker, the forecast is more useful for confirmation of an ongoing recession than it is as an early warning; it is simply too late for the forecast to be acted upon in order to prevent a recession. It would mean implementing a policy response with typical delays, while a low threshold would produce too many false alarms. Avoiding a recession requires forward-looking indicators such as the term spread.


#4.4b
roc_3 <- roc(rec_fc_3$y, rec_fc_3$logit_unemp, quiet = TRUE)
plot(roc_3, legacy.axes = TRUE)

rec_fc_3 |>
  mutate(bin = cut(logit_unemp, c(0, 0.1, 0.2, 0.4, 1))) |>
  group_by(bin) |>
  summarise(months = n(),
            avg_forecast = mean(logit_unemp),
            share_recession = mean(y))
#The forecasts are only partly well calibrated: the 0.1–0.2 group is about right (13.4% forecast vs. 11.8% actual), but the lowest group is too high (6.9% vs. 0.4%), the 0.2–0.4 group is too low (27.8% vs. 44.7%), and the top group is too high (60.9% vs. 41.7%, though only 24 months). So the model ranks months well but its probabilities shouldn't be taken literally.

#4.4c
rec_fc_3 |>
  summarise(TPR = mean(logit_unemp[y == 1] > 0.25),
            FPR = mean(logit_unemp[y == 0] > 0.25))

#What the numbers tell us: The forecast at the 25% level signals a recession during 49% of the months which eventually become recessions (TPR = 0.491), meaning that the manufacturer will miss half of them. In addition, it gives a false alarm during 5.8% of the non-recession months (FPR = 0.0582).
#Raise or reduce? The threshold ought to be reduced. When the cutoff is lower, there will be more months considered as potentially dangerous, hence more true signals (increased TPR) and fewer missed opportunities. Of course, there will also be more false alarms (increased FPR), but since missing is far more expensive than giving an unnecessary warning, then it's worth it.


