//
// usrsctp port of UERANSIM src/lib/sctp/internal.cpp (NWDAF-AIaaS V3 testbed).
//
// The evaluation host kernel has no SCTP (CONFIG_IP_SCTP not set), but raw IP sockets for protocol 132 are
// available. This file keeps UERANSIM's internal SCTP interface (int descriptors, same functions and handler
// callbacks) and implements it with the userspace SCTP stack usrsctp (libusrsctp 0.9.5) running over raw IPv4,
// so NGAP still travels as SCTP (PPID 60) on the wire. Only IPv4 is supported.
//
// Original: Copyright (c) 2027 ALİ GÜNGÖR, https://github.com/aligungr/UERANSIM (GPL-3.0); this port is
// distributed under the same licence.
//

#include "internal.hpp"
#include "types.hpp"

#include <cerrno>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <vector>

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <usrsctp.h>

#define RECEIVE_BUFFER_SIZE 8192u

namespace sctp
{

static std::mutex g_mutex;
static std::vector<struct socket *> g_sockets; // descriptor d -> g_sockets[d - 1]
static bool g_initialized = false;

static void DebugPrintf(const char *format, ...)
{
    (void)format;
}

static void EnsureInit()
{
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!g_initialized)
    {
        usrsctp_init(0, nullptr, DebugPrintf); // UDP encapsulation port 0: SCTP directly over raw IPv4
        usrsctp_sysctl_set_sctp_blackhole(0);
        g_initialized = true;
    }
}

static int Register(struct socket *s)
{
    std::lock_guard<std::mutex> lock(g_mutex);
    g_sockets.push_back(s);
    return static_cast<int>(g_sockets.size());
}

static struct socket *Sock(int sd)
{
    std::lock_guard<std::mutex> lock(g_mutex);
    if (sd <= 0 || static_cast<size_t>(sd) > g_sockets.size())
        return nullptr;
    return g_sockets[sd - 1];
}

[[noreturn]] static void ThrowError(const std::string &prefix)
{
    throw SctpError(prefix);
}

[[noreturn]] static void ThrowError(const std::string &prefix, int err)
{
    throw SctpError(prefix + std::string(strerror(err)));
}

static sockaddr_in ToAddr4(const std::string &address, uint16_t port)
{
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons(port);
    if (inet_pton(AF_INET, address.c_str(), &a.sin_addr) != 1)
        ThrowError("Bad IPv4 address (usrsctp port supports IPv4 only).");
    return a;
}

int CreateSocket(const std::string &address)
{
    (void)address;
    EnsureInit();
    struct socket *s = usrsctp_socket(AF_INET, SOCK_STREAM, IPPROTO_SCTP, nullptr, nullptr, 0, nullptr);
    if (s == nullptr)
        ThrowError("SCTP (usrsctp) socket could not be created: ", errno);
    const int on = 1;
    if (usrsctp_setsockopt(s, IPPROTO_SCTP, SCTP_RECVRCVINFO, &on, sizeof(on)) < 0)
        ThrowError("SCTP_RECVRCVINFO failed: ", errno);
    return Register(s);
}

void BindSocket(int sd, const std::string &address, uint16_t port)
{
    sockaddr_in a = ToAddr4(address, port);
    if (usrsctp_bind(Sock(sd), reinterpret_cast<sockaddr *>(&a), sizeof(a)) < 0)
        ThrowError("SCTP bind failed: ", errno);
}

void SetInitOptions(int sd, int maxRxStreams, int maxTxStreams, int maxAttempts, int initTimeoutMs)
{
    sctp_initmsg init{};
    init.sinit_max_instreams = maxRxStreams;
    init.sinit_num_ostreams = maxTxStreams;
    init.sinit_max_attempts = maxAttempts;
    init.sinit_max_init_timeo = initTimeoutMs;
    if (usrsctp_setsockopt(Sock(sd), IPPROTO_SCTP, SCTP_INITMSG, &init, sizeof(init)) < 0)
        ThrowError("SCTP SCTP_INITMSG option failed: ", errno);
}

void SetEventOptions(int sd)
{
    const uint16_t types[] = {SCTP_ASSOC_CHANGE, SCTP_PEER_ADDR_CHANGE, SCTP_SEND_FAILED_EVENT, SCTP_REMOTE_ERROR,
                              SCTP_SHUTDOWN_EVENT, SCTP_PARTIAL_DELIVERY_EVENT};
    for (uint16_t t : types)
    {
        sctp_event ev{};
        ev.se_assoc_id = SCTP_ALL_ASSOC;
        ev.se_type = t;
        ev.se_on = 1;
        if (usrsctp_setsockopt(Sock(sd), IPPROTO_SCTP, SCTP_EVENT, &ev, sizeof(ev)) < 0)
            ThrowError("SCTP SCTP_EVENT option failed: ", errno);
    }
}

void StartListening(int sd)
{
    if (usrsctp_listen(Sock(sd), 10) < 0)
        ThrowError("SCTP socket could not listen: ", errno);
}

void CloseSocket(int sd)
{
    if (auto *s = Sock(sd))
        usrsctp_close(s);
}

void Accept(int sd)
{
    sockaddr_in a{};
    socklen_t len = sizeof(a);
    if (usrsctp_accept(Sock(sd), reinterpret_cast<sockaddr *>(&a), &len) == nullptr)
        ThrowError("SCTP accept failure: ", errno);
}

void Connect(int sd, const std::string &address, uint16_t port)
{
    addrinfo hints{};
    hints.ai_family = AF_INET;
    addrinfo *result = nullptr;
    if (getaddrinfo(address.c_str(), std::to_string(port).c_str(), &hints, &result) != 0 || result == nullptr)
        ThrowError("SCTP getaddrinfo failure: ", errno);
    int rc = usrsctp_connect(Sock(sd), result->ai_addr, result->ai_addrlen);
    int err = errno;
    freeaddrinfo(result);
    if (rc < 0)
        ThrowError("SCTP could not connect: ", err);
}

void SendMessage(int sd, const uint8_t *buffer, size_t length, int ppid, uint16_t stream)
{
    sctp_sndinfo info{};
    info.snd_sid = stream;
    info.snd_ppid = htonl(static_cast<uint32_t>(ppid));
    if (usrsctp_sendv(Sock(sd), buffer, length, nullptr, 0, &info, sizeof(info), SCTP_SENDV_SNDINFO, 0) < 0)
        ThrowError("SCTP send message failure: ", errno);
}

void ReceiveMessage(int sd, uint32_t ppid, ISctpHandler *handler)
{
    uint8_t buffer[RECEIVE_BUFFER_SIZE];
    sockaddr_in from{};
    socklen_t fromLen = sizeof(from);
    sctp_rcvinfo rcv{};
    socklen_t infoLen = sizeof(rcv);
    unsigned int infoType = 0;
    int flags = 0;

    ssize_t r = usrsctp_recvv(Sock(sd), buffer, RECEIVE_BUFFER_SIZE, reinterpret_cast<sockaddr *>(&from), &fromLen,
                              &rcv, &infoLen, &infoType, &flags);
    if (r < 0)
    {
        if (errno == ECONNRESET)
        {
            if (handler)
                handler->onConnectionReset();
            return;
        }
        ThrowError("SCTP receive message failure: ", errno);
    }
    if (r == 0)
        return;
    if (!(flags & MSG_EOR))
        ThrowError("SCTP partial message received, which is not handled");

    if (flags & MSG_NOTIFICATION)
    {
        auto *n = reinterpret_cast<union sctp_notification *>(buffer);
        if (n->sn_header.sn_type == SCTP_SHUTDOWN_EVENT)
        {
            if (handler)
                handler->onAssociationShutdown();
        }
        else if (n->sn_header.sn_type == SCTP_ASSOC_CHANGE)
        {
            const auto &sac = n->sn_assoc_change;
            if (sac.sac_state == SCTP_COMM_UP)
            {
                if (handler)
                    handler->onAssociationSetup(static_cast<int>(sac.sac_assoc_id), sac.sac_inbound_streams,
                                                sac.sac_outbound_streams);
            }
            else if (sac.sac_state == SCTP_COMM_LOST || sac.sac_state == SCTP_SHUTDOWN_COMP)
            {
                if (handler)
                    handler->onAssociationShutdown();
            }
            else if (handler)
                handler->onUnhandledNotification();
        }
        else if (handler)
            handler->onUnhandledNotification();
        return;
    }

    uint16_t stream = (infoType == SCTP_RECVV_RCVINFO) ? rcv.rcv_sid : 0;
    (void)ppid; // as in the original, a mismatching PPID is tolerated
    handler->onMessage(buffer, static_cast<size_t>(r), stream);
}

} // namespace sctp
