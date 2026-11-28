// A PAM-free keyboard-interactive data host for the system SSH client.
// It serves one connection on private loopback and never executes a command.
#include <arpa/inet.h>
#include <libssh/libssh.h>
#include <libssh/server.h>
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>

static int authenticate(ssh_session session, ssh_message message, int *password_verified) {
    if (ssh_message_subtype(message) != SSH_AUTH_METHOD_INTERACTIVE) {
        ssh_message_auth_set_methods(message, SSH_AUTH_METHOD_INTERACTIVE);
        return ssh_message_reply_default(message);
    }
    if (!ssh_message_auth_kbdint_is_response(message)) {
        const char *questions[] = {"Instrument password:", "One-time code from your token:"};
        char echo[] = {0, 0};
        return ssh_message_auth_interactive_request(message, "", "", 2, questions, echo);
    }
    const int count = ssh_userauth_kbdint_getnanswers(session);
    if (count == 2 && strcmp(ssh_userauth_kbdint_getanswer(session, 0), "instrument-password") == 0) {
        *password_verified = 1;
        if (strcmp(ssh_userauth_kbdint_getanswer(session, 1), "219306") == 0)
            return ssh_message_auth_reply_success(message, 0);
        const char *retry[] = {"One-time code from your token:"};
        char echo[] = {0};
        return ssh_message_auth_interactive_request(message, "", "Your token code was rejected.", 1, retry, echo);
    }
    if (*password_verified && count == 1 && strcmp(ssh_userauth_kbdint_getanswer(session, 0), "219306") == 0)
        return ssh_message_auth_reply_success(message, 0);
    return ssh_message_reply_default(message);
}

int main(int argc, char **argv) {
    ssh_bind listener = ssh_bind_new();
    ssh_session session = ssh_new();
    unsigned port = 0;
    struct sockaddr_in address;
    socklen_t size = sizeof(address);
    if (argc != 2 || !listener || !session ||
        ssh_bind_options_set(listener, SSH_BIND_OPTIONS_BINDADDR, "127.0.0.1") != SSH_OK ||
        ssh_bind_options_set(listener, SSH_BIND_OPTIONS_BINDPORT, &port) != SSH_OK ||
        ssh_bind_options_set(listener, SSH_BIND_OPTIONS_HOSTKEY, argv[1]) != SSH_OK ||
        ssh_bind_listen(listener) != SSH_OK ||
        getsockname(ssh_bind_get_fd(listener), (struct sockaddr *)&address, &size) < 0)
        return 1;
    printf("%u\n", ntohs(address.sin_port));
    fflush(stdout);
    if (ssh_bind_accept(listener, session) != SSH_OK || ssh_handle_key_exchange(session) != SSH_OK)
        return 1;
    ssh_set_auth_methods(session, SSH_AUTH_METHOD_INTERACTIVE);
    int password_verified = 0;
    ssh_channel channel = NULL;
    ssh_message m;
    while ((m = ssh_message_get(session))) {
        const int type = ssh_message_type(m), subtype = ssh_message_subtype(m);
        if (type == SSH_REQUEST_AUTH) {
            if (authenticate(session, m, &password_verified) != SSH_OK) return 1;
        } else if (type == SSH_REQUEST_SERVICE) {
            ssh_message_service_reply_success(m);
        } else if (type == SSH_REQUEST_CHANNEL_OPEN && subtype == SSH_CHANNEL_SESSION) {
            channel = ssh_message_channel_request_open_reply_accept(m);
        } else if (type == SSH_REQUEST_CHANNEL && subtype == SSH_CHANNEL_REQUEST_EXEC && channel) {
            ssh_message_channel_request_reply_success(m);
            ssh_channel_request_send_exit_status(channel, 0);
            ssh_channel_send_eof(channel);
            ssh_channel_close(channel);
            ssh_channel_free(channel);
            channel = NULL;
        } else {
            ssh_message_reply_default(m);
        }
        ssh_message_free(m);
    }
    ssh_free(session);
    ssh_bind_free(listener);
    return 0;
}
