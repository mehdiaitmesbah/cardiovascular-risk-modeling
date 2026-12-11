# Projet de microéconométrie. Exécution depuis la racine, avec R de base.
dir.create("results", showWarnings = FALSE)
d <- read.csv("data/cardio_train_modified.csv", sep = ";", dec = ".", check.names = FALSE)
names(d) <- trimws(names(d))
stopifnot(all(d$cardio %in% 0:1), all(d$taille > 0), all(d$femme == (d$genre == 2)))
d$groupe_2 <- as.integer(d$genre == 2)
d$IMC <- d$poids / (d$taille / 100)^2
formule <- cardio ~ age_annees + taille + arterielle_systolique + arterielle_diastolique +
  glucose + cholesterol + fumeur + alcool + groupe_2 + actif_physiquement + poids + IMC
stopifnot(!anyNA(model.frame(formule, d, na.action = na.pass)))
print(table(d$cardio))
print(summary(d))
lineaire <- lm(formule, d)
print(summary(lineaire))
# VIF des régresseurs continus ou codés numériquement dans le modèle initial.
print(diag(solve(cor(model.matrix(lineaire)[, -1]))))
liens <- c("logit", "probit")
# Réplication historique : conserver les avertissements, notamment sur la convergence.
for (lien in liens) {
  m <- glm(formule, data = d, family = binomial(link = lien))
  print(summary(m))
  print(c(convergence = m$converged, iterations = m$iter))
  if (m$converged) {
    print(c(AIC = AIC(m), BIC = BIC(m), pseudo_R2 = 1 - deviance(m)/m$null.deviance))
  } else {
    message(lien, " : estimation instable, ne pas retenir ses critères pour choisir le modèle.")
  }
}

# Extension : comparaison des deux liens sur les mêmes lignes de test.
ordre <- with(d, arterielle_systolique > arterielle_diastolique & arterielle_diastolique > 0)
id <- as.numeric(seq_len(nrow(d)))
for (i in 1:3) id <- (id * 48271) %% 2147483647
test <- (id %% 100) < 20
mesures <- c("taille", "poids", "arterielle_systolique", "arterielle_diastolique")
sensibilite <- ordre
for (nom in mesures) {
  x <- d[[nom]]
  bornes <- quantile(x[ordre & !test], c(.01, .99))
  sensibilite <- sensibilite & x >= bornes[1] & x <= bornes[2]
}
d$glucose <- factor(d$glucose)
d$cholesterol <- factor(d$cholesterol)
formule2 <- update(formule, . ~ . - taille - poids)
jeux <- list(ordre = ordre, sensibilite = sensibilite)
resultats <- list()
for (nom in names(jeux)) {
  train <- d[jeux[[nom]] & !test, ]
  validation <- d[jeux[[nom]] & test, ]
  y <- validation$cardio
  n <- sum(y)
  stopifnot(n > 0, n < length(y))
  pdf(file.path("results", paste0("roc_", nom, ".pdf")), width = 7, height = 6)
  plot(0:1, 0:1, type = "n", xlab = "1 - Spécificité", ylab = "Sensibilité",
       main = paste("Courbes ROC sur le jeu de test -", nom))
  abline(0, 1, col = "gray", lty = 2)
  for (lien in liens) {
    fit <- glm(formule2, data = train, family = binomial(link = lien),
               control = glm.control(maxit = 100, epsilon = 1e-10))
    stopifnot(fit$converged)
    p <- predict(fit, newdata = validation, type = "response")
    auc <- (sum(rank(p)[y == 1]) - n*(n+1)/2)/(n*(length(y)-n))
    resultats[[paste(nom, lien)]] <- data.frame(analyse = nom, modele = lien,
      apprentissage = nrow(train), test = length(y), AUC = auc, Brier = mean((y-p)^2))
    o <- order(p, decreasing = TRUE)
    fins <- !duplicated(p[o], fromLast = TRUE)
    lines(c(0, cumsum(1-y[o])[fins]/sum(1-y)), c(0, cumsum(y[o])[fins]/n),
          col = match(lien, liens), lwd = 2, lty = match(lien, liens))
  }
  legend("bottomright", legend = liens, col = 1:2, lty = 1:2, lwd = 2)
  dev.off()
}
bilan <- do.call(rbind, resultats)
print(bilan)
write.csv(bilan, "results/validation_R.csv", row.names = FALSE)
