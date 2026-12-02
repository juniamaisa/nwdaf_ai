#!/usr/bin/env bash
# V3 audit: transport security and authorization enforcement as seen from the UPF network namespace (where the DEE
# runs). Uses the experimental PKI in deployment/secrets; the DEE key is copied into the UPF container temporarily.
set -u
cd "$(dirname "$0")/.."
U=${NWDAF_PROJECT:-nwdaf5gc}-upf-1; M=https://10.55.0.40:8443
docker cp secrets/ca.crt $U:/tmp/ca.crt; docker cp secrets/dee.crt $U:/tmp/d.crt; docker cp secrets/dee.key $U:/tmp/d.key
docker exec $U sh -c "
echo '1 TLS without client certificate:'; curl -s -o /dev/null -w '%{http_code} %{errormsg}\n' --http2 -k $M/health
echo '2 cleartext HTTP/2 to the manager port:'; curl -s -o /dev/null -w '%{http_code} %{errormsg}\n' --http2-prior-knowledge http://10.55.0.40:8443/health
echo '3 mTLS session parameters:'; curl -sv --http2 --cacert /tmp/ca.crt --cert /tmp/d.crt --key /tmp/d.key $M/health 2>&1 | grep -E 'SSL connection|ALPN: server|subjectAltName'
for p in 'GET /admin/state' 'POST /mtcp/requests' 'POST /mep/reports'; do set -- \$p
  echo \"4 mTLS, no token, \$1 \$2:\"; curl -s -o /dev/null -w '%{http_code}\n' --http2 --cacert /tmp/ca.crt --cert /tmp/d.crt --key /tmp/d.key -X \$1 -H 'content-type: application/json' -d '{}' $M\$2; done
echo '5 mTLS, forged token, POST /mep/reports:'; curl -s -w ' %{http_code}\n' --http2 --cacert /tmp/ca.crt --cert /tmp/d.crt --key /tmp/d.key -H 'Authorization: Bearer x.y.z' -H 'content-type: application/json' -X POST -d '{}' $M/mep/reports
echo '6 NRF (Open5GS) SBI, cleartext HTTP/2, no authentication:'; curl -s -o /dev/null -w '%{http_code} HTTP/%{http_version}\n' --http2-prior-knowledge 'http://10.55.0.10:7777/nnrf-disc/v1/nf-instances?target-nf-type=NWDAF&requester-nf-type=UPF'
echo '7 NRF access-token endpoint:'; curl -s -o /dev/null -w '%{http_code}\n' --http2-prior-knowledge -X POST -d 'grant_type=client_credentials' http://10.55.0.10:7777/oauth2/token
rm -f /tmp/d.key /tmp/d.crt /tmp/ca.crt"
