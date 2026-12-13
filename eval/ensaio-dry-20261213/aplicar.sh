#!/usr/bin/env bash
# Ensaio do DRY no Unlimited-OCR-2 (13/12/2026), namespace ocr.
#   aplicar     cria o Secret de aviso e o CronJob ensaio-dry
#   verificar   roda verificar.py num Job sem GPU (testes do processador, flag, runner, condições)
#   teste       manda já um aviso [teste] com as condições de agora, num Job sem GPU
#   estado      mostra o CronJob, os Jobs, o estado.json e o fim do log
#   remover     apaga o CronJob, os Jobs do ensaio e o Secret; a saída em /srv fica
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd)
NS=ocr
L=app.kubernetes.io/name=unlimited-ocr-ensaio-dry
SAIDA=/srv/unlimited-ocr/outputs/ensaio-dry-20261213

# Job sem GPU a partir do CronJob: troca o comando e o MODO, tira a GPU e o runtime da nvidia.
job_sem_gpu() {
  local nome=$1 modo=$2; shift 2
  kubectl -n "$NS" create job "$nome" --from=cronjob/ensaio-dry --dry-run=client -o json \
    | python3 -c '
import json, sys
j = json.load(sys.stdin); s = j["spec"]["template"]["spec"]; c = s["containers"][0]
s.pop("runtimeClassName", None)
c["resources"] = {"requests": {"cpu": "500m", "memory": "2Gi"}, "limits": {"memory": "6Gi"}}
c["env"] = [e for e in c["env"] if e["name"] != "MODO"] + [{"name": "MODO", "value": sys.argv[1]}]
if len(sys.argv) > 2:
    c["command"] = sys.argv[2:]
j["spec"]["activeDeadlineSeconds"] = 1200
print(json.dumps(j))' "$modo" "$@" \
    | kubectl apply -f -
  kubectl -n "$NS" wait --for=condition=complete "job/$nome" --timeout=900s \
    || { kubectl -n "$NS" logs "job/$nome" --tail=80 || true; exit 1; }
  kubectl -n "$NS" logs "job/$nome" --tail=80
}

case "${1:-}" in
  aplicar)
    # Copia o bot do Telegram (contact point do Grafana) e o token do usuário `webhook` do ntfy
    # para o Secret `notificacao`. Nenhum valor passa pela tela nem por disco.
    python3 - "$NS" <<'PY' | kubectl apply -f - >/dev/null
import base64, json, subprocess, sys, yaml
def segredo(ns, nome, chave):
    saida = subprocess.run(["kubectl", "-n", ns, "get", "secret", nome, "-o", "json"],
                           check=True, capture_output=True, text=True).stdout
    return base64.b64decode(json.loads(saida)["data"][chave]).decode()
pontos = yaml.safe_load(segredo("licitaeasy", "licitaeasy-observability-grafana-alerting", "contactpoints.yaml"))
tg = next(r for c in pontos["contactPoints"] for r in c["receivers"] if r["type"] == "telegram")["settings"]
tokens = dict(t.split(":")[:2] for t in segredo("ntfy", "ntfy-auth", "NTFY_AUTH_TOKENS").split(",") if t)
print(json.dumps({"apiVersion": "v1", "kind": "Secret", "type": "Opaque",
                  "metadata": {"name": "notificacao", "namespace": sys.argv[1],
                               "labels": {"app.kubernetes.io/name": "unlimited-ocr-ensaio-dry"}},
                  "stringData": {"TELEGRAM_TOKEN": tg["bottoken"], "TELEGRAM_CHAT_ID": str(tg["chatid"]),
                                 "NTFY_TOKEN": tokens["webhook"]}}))
PY
    echo "secret/notificacao aplicado em $NS (TELEGRAM_TOKEN, TELEGRAM_CHAT_ID, NTFY_TOKEN)"
    kubectl apply -f "$D/cronjob.yaml"
    kubectl -n "$NS" get cronjob ensaio-dry
    ;;
  verificar)
    job_sem_gpu "ensaio-dry-verificar-$(date +%H%M%S)" verificar python /data/ensaio-dry-20261213/codigo/verificar.py
    ;;
  teste)
    job_sem_gpu "ensaio-dry-teste-$(date +%H%M%S)" teste
    ;;
  estado)
    kubectl -n "$NS" get cronjob ensaio-dry || true
    kubectl -n "$NS" get jobs -l "$L" || true
    [ -f "$SAIDA/estado.json" ] && cat "$SAIDA/estado.json" || echo "sem estado.json (o ensaio não partiu)"
    j=$(kubectl -n "$NS" get jobs -l "$L" --sort-by=.metadata.creationTimestamp -o name | tail -1)
    [ -n "$j" ] && kubectl -n "$NS" logs "$j" --tail=15 || true
    ;;
  remover)
    kubectl -n "$NS" delete cronjob ensaio-dry --ignore-not-found
    kubectl -n "$NS" delete jobs -l "$L" --ignore-not-found
    kubectl -n "$NS" delete secret notificacao --ignore-not-found
    ;;
  *) echo "uso: $0 aplicar|verificar|teste|estado|remover"; exit 1 ;;
esac
