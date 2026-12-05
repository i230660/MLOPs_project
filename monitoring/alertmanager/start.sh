#!/bin/sh
set -eu

umask 077
config=/tmp/nvda-alertmanager.yml
cp /etc/nvda/alertmanager.yml "$config"
if [ -n "${SLACK_WEBHOOK_URL:-}" ]; then
    printf '%s' "$SLACK_WEBHOOK_URL" > /tmp/nvda-slack-webhook
    cat >> "$config" <<'YAML'
    slack_configs:
      - api_url_file: /tmp/nvda-slack-webhook
        channel: ''
        send_resolved: true
        title: '{{ .Status | toUpper }} {{ .CommonLabels.alertname }} ({{ .CommonLabels.severity }})'
        text: |-
          {{ range .Alerts -}}
          {{ .Annotations.summary }}{{ with .Labels.feature }} ({{ . }}){{ end }}
          {{ with .Labels.instance }}Instance: {{ . }}{{ end }}
          Measured value: {{ .Annotations.value }}
          Started (UTC): {{ .StartsAt.Format "2006-01-02T15:04:05Z07:00" }}
          {{ end }}
YAML
fi
unset SLACK_WEBHOOK_URL
if [ "${1:-}" = "--check-config" ]; then
    exec /bin/amtool check-config "$config"
fi
exec /bin/alertmanager --config.file="$config" --storage.path=/alertmanager
