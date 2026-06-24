#####coleta e organiza dado para atualizacao limiares meteorologicos########
#author: "Claudia Codeço"
#2022

### BIBLIOTECAS NECESSÁRIAS


library(AlertTools)
library(lubridate)
library(RPostgreSQL)
library(forecast)
library(MASS)
library(tidyverse)
library(assertthat)


# parte 1: capturar os dados de casos e clima
# conexão:
# ssh -f infodengue@info.dengue.mat.br -L 5432:localhost:5432 -nNTC
con <- dbConnect(drv = dbDriver("PostgreSQL"), dbname = "dengue", 
                 user = "dengue", host = "localhost", 
                 password = pw)

out <- "dadosclima2025_"
ufs <-  c("Roraima","Amapá","Acre",
                  "Amazonas","Pará","Rondônia","Tocantins",
                  "Maranhão","Piauí","Ceará","Rio Grande do Norte",
                  "Paraíba","Pernambuco","Alagoas","Sergipe","Bahia",
                  "Goiás", "Distrito Federal","Mato Grosso" , "Mato Grosso do Sul",
                  "Minas Gerais", "Espírito Santo","Rio de Janeiro",
                  "São Paulo","Paraná", "Santa Catarina", "Rio Grande do Sul")
sigla <- c("RR","AP","AC","AM","PA","RO","TO","MA","PI","CE","RN",
                     "PB","PE","AL","SE","BA","GO","DF","MT","MS","MG","ES","RJ",
                     "SP","PR","SC","RS")


captura_casos_clima <- function(estado, sig){
  print(sig)
  # cidades --------------------------------
  cidades <- getCidades(uf = estado)
  casosDengue <- getCases(cidades$municipio_geocodigo, dataini = "sinpri", cid10 = "A90")
  casosChik <- getCases(cidades$municipio_geocodigo, dataini = "sinpri", cid10 = "A92.0")
  #casosZika <- getCases(cidades$municipio_geocodigo, dataini = "sinpri", cid10 = "A92.8")

  nome <- paste0(out ,sig,".RData")

  #estações meteorologicas
  wu <- getWUstation(cidades$municipio_geocodigo)
  wus <- unique(c(wu$codigo_estacao_wu, wu$estacao_wu_sec))
  wus <- na.omit(wus)
  clima <- getWU(wus, vars = c("temp_min","temp_max","temp_med","umid_max","umid_med","umid_min"))
  message(paste(nome, "saved"))
  save(casosDengue, casosChik, clima, wu, file = nome) 
  
} 
i = 26
for(i in 1:27) captura_casos_clima(estado = ufs[i], sig = sigla[i])
dbDisconnect(con)

# parte 2 ----

# limpeza dados meteorologicos

arqs <- dir("parameters/dados")
i = 23
load(paste0("parameters/dados/",arqs[i]))
est <- unique(clima$estacao)
print(est)
for(e in est) {
  d <- clima %>%
    filter(estacao == e)
  d$umid_max[d$umid_max > 100] <- 100
  d$umid_min[d$umid_min > 100] <- 100
  d$temp_med[d$temp_min > 40] <- 40
  d$temp_min[d$temp_max > 40] <- 40
  
  par(mfrow = c(2,1), mar = c(2,4,4,2))
  plot(d$temp_max, type = "l", ylab = "temp", main = e)
  lines(d$temp_min, col = 2)
  plot(d$umid_max, type = "l", ylab = "umid")
  lines(d$umid_min, col = 2)
}


# parte 2 ----

#JUNTANDO OS DADOS de casos e clima e salva no mesmo arquivo da parte 1
# salvos numa pasta separada
arqs <- dir("parameters/dados")

juntadados <- function(arq){
  load(paste0("parameters/dados/",arq))
  message(paste("juntando dados de", arq))
  
  casosD <- casosDengue[, c("SE", "cidade", "casos", "nome", "pop")] %>%
  left_join(wu, by = c("cidade" = "municipio_geocodigo")) %>% 
  left_join(clima, by = c("SE"="SE", "estacao_wu_sec" = "estacao")) %>%
  mutate(ano = floor(SE/100),
         sem = SE-ano*100) %>%
  rename(dengue = casos)

  casosC <- casosChik %>%
    mutate(ano = floor(SE/100),
          sem = SE - ano*100) %>%
    rename(chik = casos) %>%
      select(SE, cidade, chik)

  casos <- casosD %>%
  left_join(casosC) 
  casos$casos <- casos$dengue + casos$chik #+ casos$zika
  save(casos, casosChik, casosDengue, wu, clima, file = paste0("parameters/dados/",arq))
  casos
}

for(i in 2:27) x <- juntadados(arqs[i])

#casos <- casos %>% # para juntar regional 
#left_join(cidades, by = c("cidade" = "municipio_geocodigo"))

# parte 3: calcular Rt por cidade para chik, dengue e ambos e imputar var climaticas ----
# d é a tabela de dados de um estado
# ref generation time chik https://bmcmedicine.biomedcentral.com/articles/10.1186/s12916-020-01674-y

arqs <- dir("parameters/dados")
calcRt <- function(arq){
  load(paste0("parameters/dados/",arq))
  message(paste("calculando Rt de", arq))
  municipios <- unique(casos$cidade)
  res <- data.frame() 
  for (x in municipios){
    cas.x <- casos %>% 
      filter(cidade == x) %>%
      Rt(count = "dengue", gtdist="normal", meangt=3, sdgt = 1) %>%
      rename(Rt.de = Rt, lwr.de = lwr, upr.de = upr, p1.de = p1) %>%
      mutate(inc.de = dengue/pop*100000)  %>%
      Rt(count = "chik", gtdist="normal", meangt=2.5, sdgt = 1) %>%
      rename(Rt.ch = Rt, lwr.ch = lwr, upr.ch = upr, p1.ch = p1) %>%
      mutate(inc.ch = chik/pop*100000)  %>%
      Rt(count = "casos", gtdist="normal", meangt=3, sdgt = 1) %>%
      mutate(inc = casos/pop*100000)  %>%
      arrange(SE) 
    
    res <- rbind(res, cas.x)
  }
  res$umid_max[res$umid_max > 100] <- 100
  res$umid_med[res$umid_med > 100] <- 100
  res$umid_min[res$umid_min > 100] <- 100
  
  res$temp_med[res$temp_med > 40] <- 40
  res$temp_min[res$temp_min > 40] <- 40
  
  res$Rt1.de <- factor(res$lwr.de > 1 ,labels = c("Rt<=1", "Rt>1"))
  res$Rt1.ch <- factor(res$lwr.ch > 1 ,labels = c("Rt<=1", "Rt>1"))
  res$Rt1 <- factor(res$lwr > 1 ,labels = c("Rt<=1", "Rt>1"))
  
  save(casos, casosChik, casosDengue, wu, clima, res, file = paste0("parameters/dados/",arq))
  res
}

for(i in 1:27) dadosRt <- calcRt(arqs[i])

# Parte 4 : incluir info regional ----

load("parameters/cidades_infodengue.RData")

for(i in 1:27){
  arq <- arqs[i]
  load(paste0("parameters/dados/",arq))
  res <- res %>%
    left_join(cidregionais, by = c("cidade" = "municipio_geocodigo"))
  save(casos, casosChik, casosDengue, wu, clima, res, file = paste0("parameters/dados/",arq))
  rm(res, casos)
}

# Parte 5 : Split dates for training and test sets, within the studied period ----
#set.seed(123)
#load(paste0("parameters/dados/",arqs[1]))
#rm(casosChik, casos, casosDengue, clima, wu)

#dates <- unique(res$SE)[10:658]  # to remove the first weeks with NA

#train.dates <- sample(dates, size = 0.75*length(dates))
#test.dates <- dates[!(dates %in% train.dates)]
 #rm(res)


# Parte 6 : find best tree model for each regional ----
library(partykit)
library(Hmisc)
load(paste0("parameters/dados/",arqs[i]))

fit.trees <- function(arq){
  load(paste0("parameters/dados/",arq))  # dados do estado

  # analise por regional
  regs <- unique(res$nome_regional)
  print(regs)
  trees <- list()
  
  for(r in 1:length(regs)){
    tr <- list() # guardar resultado da regional
    print(regs[r])
    res1 <- res %>%
      filter(nome_regional == regs[r]) %>%
      group_by(cidade) %>%
      mutate(temp_min = round(temp_min,1),
             temp_max = round(temp_max,1),
             umid_min = round(umid_min,1),
             umid_max = round(umid_max,1),
             temp_min_1 = Lag(temp_min, 1),
             temp_max_1 = Lag(temp_max, 1),
             umid_min_1 = Lag(umid_min, 1),
             umid_max_1 = Lag(umid_max, 1),
             temp_min_2 = Lag(temp_min, 2),
             temp_max_2 = Lag(temp_max, 2),
             umid_min_2 = Lag(umid_min, 2),
             umid_max_2 = Lag(umid_max, 2),
             temp_min_3 = Lag(temp_min, 3),
             temp_max_3 = Lag(temp_max, 3),
             umid_min_3 = Lag(umid_min, 3),
             umid_max_3 = Lag(umid_max, 3),
             inc_3 = Lag(inc, 3))
    # prop Rt1
    tr$perc_Rt1_preremoval <- sum(res1$Rt1 == "Rt>1", na.rm=TRUE)/sum(!is.na(res1$Rt1))*100
    
    # removing missings:
    n <- nrow(res1)
    res1 <- res1 %>%
      filter(!is.na(Rt1)) %>%
      filter(!is.na(temp_min)) %>%
      filter(!is.na(temp_max)) %>%
      filter(!is.na(umid_min)) %>%
      filter(!is.na(umid_max)) 
    m <- n - nrow(res1)
    tr$perc_missing <- m/n*100
    # prop Rt1
    tr$perc_Rt1_posremoval <- sum(res1$Rt1 == "Rt>1", na.rm=TRUE)/sum(!is.na(res1$Rt1))*100
    
    tr$tree.c <- NA
    if(tr$perc_missing < 50 & tr$perc_Rt1_posremoval > 0.5){  #0.5%
      tr$tree.c <- ctree(
        Rt1 ~ temp_min_1 + temp_min_2 + temp_min_3 + 
          temp_max_1 + temp_max_2 + temp_max_3 +
          umid_min_1 + umid_min_2 + umid_min_3 +
          umid_max_1 + umid_max_2 + umid_max_3 +
          inc_3, 
        control = ctree_control(maxdepth = 3),
        data = res1)
    } 
    
    #plot(tr$tree.c)
    #print(tree.c)
    
    #res1$receptivo <- ifelse(res1$temp_max_2 > 27.167 | (res1$temp_max_1 <= 27.167 & res1$temp_max_2 > 31.14), "receptivo","nao receptivo") 
    #table(res1$receptivo, res1$Rt1)
    
    #tr$tree.glm <- glmtree(Rt1 ~ temp_min_1 + temp_max_1 + umid_min_1 + umid_max_1 +
    #                         temp_min_2 + temp_max_2 + umid_min_2 + umid_max_2 +
    #                         temp_min_3 + temp_max_3 + umid_min_3 + umid_max_3,
    #                       data = res1, family = binomial)
    
    #res1$receptivom <- ifelse(res1$temp_max_2 > 27.167 | (res1$temp_max_1 <= 27.167 & res1$temp_max_2 > 31.14), "receptivo","nao receptivo") 
    trees[[regs[r]]] <- tr
  }
  #names(trees) <- regs
  save(casos, casosChik, casosDengue, wu, clima, res, trees, file = paste0("parameters/dados/",arq))
  trees
}

#

for(i in 1:27) {
  print(i)
  out <- fit.trees(arqs[i])
}

## Parte 7: extracao regras de decisao ----
arqs <- dir("parameters/dados")
source("parameters/ctree_aux_fun.R")

summary.trees <- function(arq){
  load(paste0("parameters/dados/",arq))  # dados do estado
  uf <- res$uf[1]
  print(uf)
  # analise por regional
  regs <- unique(res$nome_regional)
  print(regs)
  
  # para guardar os resultados
  summ.regras <- data.frame(matrix(ncol=8,nrow=0, 
                                  dimnames=list(NULL, c("uf","regional", "nid", 
                                                        "probRt1","n",
                                                        "terminal","regra", "nRt1"))))
 
   
  for(r in 1:length(regs)){
    if(any(class(trees[[r]]$tree.c) == "party")){ # if not, = NA se nao tiver dado suficiente, ver fun acima
      ct <- trees[[r]]$tree.c
      nid <- nodeids(ct) # all nodes
        probs <- do.call("rbind", nodeapply(ct, nodeids(ct), probs_and_n, 
                                            by_node = FALSE)) # extrai a prob de Rt1 de cada no terminal
        pred <- as.data.frame(probs[nid, ])  # predito para cada no (interno ou terminal)
        if(length(nid) > 1){
        receptividade <- data.frame(nid, probRt1 = pred[,2], n = pred[,3])
        rules <- partykit:::.list.rules.party(ct)
        terminais <- as.numeric(names(rules))
        receptividade$terminal <- 0
        receptividade$terminal[terminais] <- 1
        receptividade$regra <- NA
        receptividade$regra[receptividade$terminal == 1] <- rules
        receptividade <- receptividade %>% 
          filter(!is.na(regra)) %>%
          arrange(desc(probRt1)) %>%
          mutate(uf = uf,
                 regional = regs[r],
                 nRt1 = probRt1 * n)
         summ.regras <- rbind(summ.regras, receptividade)  
      } else { # se nao gera regra (1 node)
        d <- data.frame(uf = uf, regional = regs[r], nid = 1, probRt1 = pred[2,1] , 
                        n = pred[3,1], terminal = 1, regra = "", nRt1 = pred[2,1] * pred[3,1])
        summ.regras <- rbind(summ.regras, d)
      } } else { # se nao tem dados ou pouca transmissao
      d <- data.frame(uf = uf, regional = regs[r], nid = 0, probRt1 = NA , 
                      n = length(res), terminal = NA, regra = "no fit", nRt1 = NA)
      d$nRt1 <- sum(res$Rt1 == "Rt>1")
      d$probRt1 <- d$nRt1/d$n  
      
      summ.regras <- rbind(summ.regras, d)
    }
   
    
  }
   save(casos, casosChik, casosDengue, wu, clima, res, trees, summ.regras, 
        file = paste0("parameters/dados/",arq))
  summ.regras
  }


out <- summary.trees(arqs[2])
for(i in 2:27) {
  print(i)
  ou <- summary.trees(arqs[i])
  out <- rbind(out, ou)
}

## gerando um arquivo unico  
write.csv(out, file = "all_rules_regionais_2022.csv", row.names = FALSE)

#  checking rules and pruning ----
d <- read.csv("all_rules_regionais_2022.csv") 

sigla <- c("RR","AP","AC","AM","PA","RO","TO","MA","PI","CE","RN",
           "PB","PE","AL","SE","BA","GO","DF","MT","MS","MG","ES","RJ",
           "SP","PR","SC","RS")

d$uf_reg <- paste0(d$uf, "_", d$regional)
dr <- unique(d$uf_reg)  
length(dr) # 381 regionais no arquivo  

d1 <- d[d$nid == 1,] # regra sem variavel  

#     nid     probRt1    n terminal regra uf       regional nRt1            uf_reg
#64    1 0.005511540 2903        1       AP   Área Central   16   AP_Área Central
#385   1 0.006381798 3604        1       MA Barra do Corda   23 MA_Barra do Corda
#609   1 0.005426109 3133        1       MT Araguaia Xingu   17 MT_Araguaia Xingu
#989   1 0.012738854 3140        1       RO Madeira-Mamoré   40 RO_Madeira-Mamoré
#996   1 0.007800780 3333        1       RR            Sul   26            RR_Sul

d0 <- d[d$nid == 0,] # nao gerou regra (117)
#AL AM AP BA GO MA MG MT PA PB PI PR RN RS SC SE SP 
# 1  3  1  6  3 16  4  1  6  6 11  8  1 27 14  3  6 

dd <- d[d$nid > 1,]  # geraram regras
dr <- unique(dd$uf_reg)
length(dr) # 259 regionais no arquivo 

# manter os ramos com probRt1 > 0.05 
hist(dd$probRt1, breaks = 30) 

drec <- dd[dd$probRt1 > 0.05,] 
table(drec$uf)
#AC  AL  AM  BA  CE  DF  ES  GO  MA  MG  MS  MT  PA  PB  PE  PR  RJ  RN  RO  RR  RS  SC  SE  SP 
#6  11   6  34  34   4  10  22   2  46   8  17   1  12  20  39  57  13   1   1   8   3   5 140

write.csv(drec, file = "rules_recept_regionais_2022.csv", row.names = FALSE)

ana <- drec %>%
  mutate(tem_temp_min = str_detect(regra, "temp_min"),
         tem_temp_max = str_detect(regra, "temp_max"),
         tem_umid_min = str_detect(regra, "umid_min"),
         tem_umid_max = str_detect(regra, "umid_max")) %>%
  group_by(uf_reg) %>%
  summarise(uf = unique(uf),
            regional = unique(regional),
            regras = n(),
            temp_min = sum(tem_temp_min),
            temp_max = sum(tem_temp_max),
            umid_min = sum(tem_umid_min),
            umid_max = sum(tem_umid_max)) 

table(ana$uf, ana$temp_min > 0)
table(ana$uf, ana$temp_max > 0)

write.csv(ana, "resumo_receptividade_2022.csv", row.names = FALSE)

## EXTRA ----
# pruning criteria
iid <- nid[!(nid %in% nodeids(ct, terminal = TRUE))]
(pval <- unlist(nodeapply(ct, ids = iid, FUN = function(n) info_node(n)$p.value)))
myttnc2 <- nodeprune(ct, ids = iid[pval > 1e-3])
plot(myttnc2)



#regras$regra[i] <- NA
save(casos, casosChik, casosDengue, wu, clima, res, trees, regras, file = arq)
rm(res, casos, casosChik,casosDengue,regras,trees,wu)


##############
library(mgcv)
mod <- gam(p1 ~ s(temp_min) + umid_med, data = dNc, family = betar(link = "logit"))
summary(mod)
plot(mod, shade = TRUE)
abline(h=0, col = "red")

plot(dNc$temp_min, dNc$p1)
lines(lowess(dNc$p1 ~ dNc$temp_min))

mod <- gam(Rt1 ~ s(temp_min), data = dNc, family = binomial(link = "logit"))
summary(mod)
plot(mod, shade = TRUE)
abline(h=0, col = "red")


